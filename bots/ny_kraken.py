"""Nye futures på Kraken: hvad sker der de første timer og dage, efter at en mønt kan handles? Timekurser på handler fra Krakens åbne historik.
Første time i historikken efter 1. februar 2024 tæller som start. Forsvundne futures er ikke med. Gebyr og spread 0,3 % i alt. Kun samlede tal."""
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .ny_hent import kald

B = "https://futures.kraken.com"


def en(s):
    ud, fra = [], 1704067200
    for _ in range(40):
        r = kald(f"{B}/api/charts/v1/trade/{s}/1h?from={fra}&to={int(time.time())}", .25) or {}
        c = r.get("candles") or []
        if not c: break
        ud += [(x["time"] // 1000, float(x["open"]), float(x["high"]), float(x["close"]), float(x["volume"])) for x in c]
        if not r.get("more_candles"): break
        fra = ud[-1][0] + 3600
    return np.array(ud)


def main():
    S = [(t["symbol"], t.get("openingDate", "")) for t in kald(f"{B}/derivatives/api/v3/instruments")["instruments"] if t["symbol"].startswith("PF_")]
    print(len(S), "futures", S[:2], flush=True)
    with ThreadPoolExecutor(4) as ex: R = list(ex.map(lambda x: en(x[0]), S))
    X = []
    for (s, o), a in zip(S, R):
        if len(a) < 200 or a[0, 0] < 1706745600: continue
        T, t0 = a[:, 0], a[0, 0]; aar = time.gmtime(t0).tm_year
        for vent in (1, 3, 6, 12, 24, 48, 72):
            i = np.searchsorted(T, t0 + vent * 3600)
            if i >= len(T): continue
            slut = T[i] // 86400 * 86400 + 82800
            for H in (4, 8, 24):
                j = min(np.searchsorted(T, min(T[i] + H * 3600, slut)), len(T) - 1)
                if j > i and T[j] - T[i] >= 7200: X.append((aar, vent, H, a[j, 1] / a[i, 1] - 1, a[i:j, 2].max() / a[i, 1] - 1))
    X = np.array(X); print("nye", len([1 for a in R if len(a) >= 200 and a[0, 0] >= 1706745600]))
    for vent in (1, 3, 6, 12, 24, 48, 72):
        for H in (4, 8, 24):
            o = []
            for y in (2024, 2025) + ((2026,) if os.environ.get("LAAST") else ()):
                x = X[(X[:, 0] == y) & (X[:, 1] == vent) & (X[:, 2] == H)]; r = -x[:, 3] - .003
                o.append(f"{y}: n {len(r)} snit {100 * r.mean():+.2f} % median {100 * np.median(r):+.2f} t {r.mean() / r.std() * len(r) ** .5:+.1f} værst {100 * r.min():.0f}" if len(r) > 5 else f"{y}: n {len(r)}")
            print("kort, vent", vent, "t, hold", H, "|", " | ".join(o))


if __name__ == "__main__":
    main()
