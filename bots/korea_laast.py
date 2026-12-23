"""Runde 51, del 8: 2026 åbnes én gang. Regel låst 2026-12-23 kl. 02.26 UTC, før 2026 er regnet: når Upbit melder, at en mønt sættes på (KRW, BTC eller USDT), sælges den kort på Kraken en time efter, hvis spreadet for 1.000 dollar er højst 1,5 % (vent op til 30 min), købes tilbage efter 8 timer, senest 23.50 UTC, og ved 30 % imod."""
import pickle
import time
from collections import defaultdict

import numpy as np

from .kort_bog import FIL as FIL2
from .korea_bog import FIL
from .korea_bog_an import handel


def samlet(navn, H, gear=1., fra=1704067200, til=1798000000):
    H = [h for h in H if fra <= h[0] < til]
    if len(H) < 3: print("KL", navn, "kun", len(H)); return
    a = gear * np.array([h[1] for h in H]); k = np.cumprod(np.maximum(1 + a / 100, 0)); fald = (np.r_[1, k] / np.maximum.accumulate(np.r_[1, k]) - 1).min(); m = defaultdict(lambda: 1.)
    for h, x in zip(H, a): m[time.strftime("%Y-%m", time.gmtime(h[0]))] *= 1 + x / 100
    md = (til - fra) / 2629800; print("KL %-52s n %3d snit %+.2f%% med %+.2f plus %d t %.1f værst %+.1f | 1.000 kr -> %.0f = %+.1f%%/md, største fald %.0f%% | måneder med handel %d, i plus %d, værste %+.0f%%" % (navn, len(a), a.mean(), np.median(a), (a > 0).sum(), a.mean() / a.std(ddof=1) * len(a)**.5, a.min(), 1000 * k[-1], 100 * (k[-1]**(1 / md) - 1), 100 * fald, len(m), sum(v > 1 for v in m.values()), 100 * (min(m.values()) - 1)), flush=True)


def handler(R, typ, **kw):
    g, sidst = defaultdict(list), {}
    for x in sorted(R, key=lambda q: q[0]):
        if not typ(x[2]) or x[0] - sidst.get(x[1], 0) < 86400: continue
        sidst[x[1]] = x[0]; v = handel(x, **kw)
        if v is not None and np.isfinite(v): g[x[0] // 1800 * 1800].append((v, x[1]))
    return [(t, np.mean([v for v, _ in g[t]]), "+".join(m for _, m in g[t])) for t in sorted(g)]


def main():
    R = pickle.load(open(FIL, "rb")); up = lambda y: y.startswith("noteres") and y.endswith("upbit"); A = 1767225600
    H = handler(R, up, stop=30); print("KL REGEL: Upbit-notering, ind 60 min, 8 timer, spread højst 1,5 %, stop 30 %")
    for navn, f, t in (("2024", 1704067200, 1735689600), ("2025", 1735689600, A), ("2026 (LÅST TIL NU)", A, 1798000000), ("alle tre år", 1704067200, 1798000000)): samlet(navn, H, 1., f, t)
    samlet("alle tre år, gearing 2x", H, 2.); samlet("2026, gearing 2x", H, 2., A)
    for h in H:
        if h[0] >= A: print("KM", time.strftime("%F %H:%M", time.gmtime(h[0])), h[2], "%+.1f" % h[1])
    print("KL til sammenligning i 2026 (ikke valgt):")
    for navn, kw in (("ind 30 min", dict(d=1800)), ("ind 120 min", dict(d=7200)), ("hold 6 timer", dict(h=21600)), ("hold 10 timer", dict(h=36000)), ("uden stop", dict(stop=None)), ("spread højst 1 %", dict(s=1)), ("spread højst 3 %", dict(s=3))): samlet("  2026 " + navn, handler(R, up, **{"stop": 30, **kw}), 1., A)
    for navn, typ in (("  2026 kun KRW", lambda y: y == "noteres_KRW_upbit"), ("  2026 kun BTC/USDT", lambda y: y.startswith("noteres_BTC") and y.endswith("upbit")), ("  2026 bithumb", lambda y: y == "noteres_KRW_bithumb"), ("  2026 coinone", lambda y: y == "noteres_KRW_coinone")): samlet(navn, handler(R, typ, stop=30), 1., A)
    B = pickle.load(open(FIL2, "rb")); g = defaultdict(list)
    for x in B:
        v = handel(x)
        if v is not None and np.isfinite(v): g[x[0]].append((v, x[1]))
    K = [(t, np.mean([v for v, _ in g[t]]), "") for t in sorted(g)]; samlet("Binance-meldinger alene (kendt)", K); S = sorted(H + K); samlet("BEGGE SAMMEN", S); samlet("BEGGE SAMMEN, 2x", S, 2.)
    for y, f, t in ((2024, 1704067200, 1735689600), (2025, 1735689600, A), (2026, A, 1798000000)): samlet(f"  begge sammen {y}", S, 1., f, t)


if __name__ == "__main__":
    main()
