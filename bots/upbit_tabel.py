"""Runde 51, del 11: de endelige historiske tal til siden. Krakens rentetal går kun ca. et år tilbage; handler uden rentetal får trukket gennemsnittet fra dem med (Upbit 0,69 %, Binance 0,04 %)."""
import pickle
import time
from collections import defaultdict

import numpy as np

from .kort_bog import FIL as FIL2
from .korea_bog import FIL
from .korea_bog_an import handel
from .korea_laast import samlet

UP = lambda y: y.startswith("noteres") and y.endswith("upbit")


def grupper(R, typ, dag, rente, **kw):
    g, sidst = defaultdict(list), {}
    for x in sorted(R, key=lambda q: q[0]):
        if not typ(x[2]) or x[0] - sidst.get(x[1], 0) < dag: continue
        sidst[x[1]] = x[0]; v = handel(x, **kw)
        if v is not None and np.isfinite(v): g[x[0] // 1800 * 1800].append(v - (0 if x[4] else rente))
    return [(t, float(np.mean(g[t])), "") for t in sorted(g)]


def main():
    H = grupper(pickle.load(open(FIL, "rb")), UP, 86400, .69, stop=30); B = pickle.load(open(FIL2, "rb")); K = grupper(B, lambda y: True, 1, .04); S = sorted(H + K); A = {y: int(time.mktime((y, 1, 1, 0, 0, 0, 0, 0, 0))) for y in (2024, 2025, 2026)}; A[2027] = 1798000000
    for navn, Q, g in (("upbit-1", H, 1.), ("samlet-1", S, 1.), ("samlet-2", S, 2.), ("melding-1", K, 1.)):
        samlet(navn, Q, g)
        for y in (2024, 2025, 2026): samlet(f"  {navn} {y}", Q, g, A[y], A[y + 1])
    t = np.array([x[0] for x in S]); print("KL overlap: handler, der begynder under 9 timer efter en anden:", int((np.diff(t) < 32400).sum()), "| dage mellem handler: median %.0f, længste pause %.0f" % (np.median(np.diff(t)) / 86400, np.diff(t).max() / 86400))
    r = 1.; P = []
    for a, v, _ in S: r *= 1 + v / 100; P.append((a, r))
    print("KL kurve:", " ".join("%s:%.2f" % (time.strftime("%y-%m", time.gmtime(a)), v) for a, v in P[::4]))


if __name__ == "__main__":
    main()
