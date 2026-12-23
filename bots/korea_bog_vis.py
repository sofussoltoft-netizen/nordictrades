"""Runde 51, del 7: hver Upbit-notering før 2026 på Kraken: blev der handlet, og hvad gav det? Kun afkast og spread i procent."""
import os
import pickle
import time

import numpy as np

from .korea_bog import FIL
from .korea_bog_an import LAAST, handel


def main():
    R = pickle.load(open(FIL, "rb")); sidst = {}
    for x in sorted(R, key=lambda q: q[0]):
        t, m, ty, b, F = x
        if not (ty.startswith("noteres") and ty.endswith("upbit")) or t >= LAAST or t - sidst.get(m, 0) < 86400: continue
        sidst[m] = t; sp = 100 * (b[:, 4] - b[:, 3]) / b[:, 4]; o = (b[:, 0] >= t + 3600) & (b[:, 0] < t + 5400); v = handel(x); w = handel(x, stop=30)
        i = np.flatnonzero(o & (sp <= 1.5)); top = np.nan
        if len(i): z = (b[:, 0] > b[i[0], 0]) & (b[:, 0] < min(t + 32400, t - t % 86400 + 85800)); top = 100 * (np.nanmax(b[z, 1]) / b[i[0], 3] - 1)
        foer = np.nanmedian(b[b[:, 0] < t, 1]) if (b[:, 0] < t).any() else np.nan
        print("KV", int(t), m, ty.split("_")[1], "minutter", len(b), "| spread 60-90 min: median %.2f mindst %.2f" % (np.nanmedian(sp[o]) if o.any() and np.isfinite(sp[o]).any() else np.nan, np.nanmin(sp[o]) if o.any() and np.isfinite(sp[o]).any() else np.nan), "| første time %+.1f%%" % (100 * (b[i[0], 1] / foer - 1) if len(i) and foer > 0 else np.nan), "| afkast %s stop30 %s, værst undervejs %+.0f%%" % ("ingen" if v is None else "%+.1f" % v, "ingen" if w is None else "%+.1f" % w, top), flush=True)


if __name__ == "__main__":
    main()
