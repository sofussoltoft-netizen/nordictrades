"""Runde 45: Krakens evighedsfutures er tynde. Er renten eller forskellen til mønternes rigtige kurs så skæv i timer ad gangen, at man kan leve af den (fx kort på futuren og mønten købt på Revolut X)? Pilot: fordelinger for alle futures. Kun samlede tal skrives ud."""
import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .fjern_boers import hent

T0 = 1767225600


def en(s):
    F = hent(f"https://futures.kraken.com/derivatives/api/v4/historicalfundingrates?symbol={s}").get("rates") or []; f = np.array([(time.mktime(time.strptime(x["timestamp"][:19], "%Y-%m-%dT%H:%M:%S")), float(x.get("relativeFundingRate") or 0) * 100) for x in F if x["timestamp"] >= "2026"]).reshape(-1, 2)
    ud, fra = {}, T0
    for _ in range(40):
        r = hent(f"https://futures.kraken.com/api/charts/v1/analytics/{s}/future-basis?since={fra}&to={int(time.time())}&interval=3600").get("result") or {}; t = r.get("timestamp") or []; d = (r.get("data") or {}).get("basis") or []
        for a, b in zip(t, d):
            if b is not None: ud[a] = float(b) * 100
        if not t or not r.get("more"): break
        fra = t[-1] + 3600
    return s, f, np.array(sorted(ud.items())).reshape(-1, 2)


def main():
    t0 = time.time(); S = [t["symbol"] for t in hent("https://futures.kraken.com/derivatives/api/v3/tickers")["tickers"] if t["symbol"].startswith("PF_") and not t.get("suspended")]; V = {}
    with ThreadPoolExecutor(4) as ex: R = list(ex.map(en, S))
    print("KR", len(R), "futures, sek", round(time.time() - t0), "| timer med rente pr. future (median)", np.median([len(f) for _, f, _ in R]), "| timer med forskel", np.median([len(b) for _, _, b in R]), flush=True)
    f = np.concatenate([x[1][:, 1] for x in R if len(x[1])]); print("KR rente pr. time i %, fraktiler 0,1/1/5/25/50/75/95/99/99,9:", " ".join("%.4f" % x for x in np.percentile(f, [.1, 1, 5, 25, 50, 75, 95, 99, 99.9])), flush=True)
    b = np.concatenate([x[2][:, 1] for x in R if len(x[2])]); print("KR forskel til indeks i %, fraktiler 0,1/1/5/25/50/75/95/99/99,9:", " ".join("%.3f" % x for x in np.percentile(b, [.1, 1, 5, 25, 50, 75, 95, 99, 99.9])), flush=True)
    # hvor meget rente får man de næste 6 og 20 timer, når den seneste time var over en grænse?
    for g in (.01, .02, .05, .1, .2):
        A = {1: [], -1: []}
        for s, F, _ in R:
            if len(F) < 100: continue
            x = F[:, 1]; c = np.r_[0, np.cumsum(x)]
            for t in (1, -1):
                i = np.flatnonzero(t * x[:-24] > g); i = i[(i % 24 == i % 24)]; A[t] += [(s, F[k, 0], t * (c[k + 7] - c[k + 1]), t * (c[k + 21] - c[k + 1])) for k in i]
        for t in (1, -1):
            a = A[t]
            if len(a) > 20: print("KR rente over %.2f%%/time (%s får den): %d timer, %d futures | næste 6 t: snit %.3f%%, median %.3f%% | næste 20 t: snit %.3f%%, median %.3f%%" % (g, "kort" if t > 0 else "lang", len(a), len({x[0] for x in a}), np.mean([x[2] for x in a]), np.median([x[2] for x in a]), np.mean([x[3] for x in a]), np.median([x[3] for x in a])), flush=True)
    for g in (.5, 1, 2, 3):
        for t in (1, -1):
            n, m, u, v = 0, set(), [], []
            for s, _, B in R:
                if len(B) < 100: continue
                x = B[:, 1]; i = np.flatnonzero(t * x[:-24] > g); n += len(i); m |= {s} if len(i) else set(); u += list(t * (x[i] - x[i + 1])); v += list(t * (x[i] - x[i + 6]))
            if n > 20: print("KR forskel over %.1f%% (%s): %d timer, %d futures | indsnævret efter 1 t: %.2f, efter 6 t: %.2f" % (g, "futuren for dyr" if t > 0 else "futuren for billig", n, len(m), np.mean(u), np.mean(v)), flush=True)
    D = sorted(R, key=lambda x: -np.abs(x[1][:, 1]).mean() if len(x[1]) else 0)[:25]; print("KR størst rente i snit (abs %/time, snit %/time, 24 t sum):", " | ".join("%s %.3f %.3f %.1f" % (s[3:-3], np.abs(F[:, 1]).mean(), F[:, 1].mean(), 24 * F[:, 1].mean()) for s, F, _ in D if len(F)), flush=True); print("KR færdig", round(time.time() - t0))


if __name__ == "__main__":
    main()
