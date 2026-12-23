"""Runde 45, del 2: hent alt om Krakens evighedsfutures til Actions' interne cache: rente hver time, indekskurs (mønternes rigtige pris) og de bedste bud (inkl. pris ved 1.000 dollar) hvert kvarter. DEL=i/n deler arbejdet."""
import os
import pickle
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .fjern_boers import hent

A = "https://futures.kraken.com/api/charts/v1/"
I, N = map(int, os.environ.get("DEL", "0/1").split("/")); FRA, TIL = (int(time.mktime(time.strptime(os.environ.get(k, d), "%Y-%m-%d"))) for k, d in (("FRA", "2025-01-01"), ("TIL", "2026-12-23"))); SKRIDT = int(os.environ.get("SKRIDT", 900))
FELT = [("bid", "bestPrice"), ("ask", "bestPrice"), ("bid", "slippage1k"), ("ask", "slippage1k")]


def bog(s):
    ud, fra = {}, FRA
    for _ in range(600):
        r = hent(f"{A}analytics/{s}/orderbook?since={fra}&to={TIL}&interval={SKRIDT}").get("result") or {}; T = r.get("timestamp") or []; d = r.get("data") or {}
        if not T: break
        for x in zip(T, *[[float(x) if x not in (None, "") else np.nan for x in d[a][b]] for a, b in FELT]): ud[x[0]] = x
        if not r.get("more") or T[-1] + SKRIDT >= TIL: break
        fra = T[-1] + SKRIDT
    return np.array([ud[k] for k in sorted(ud)], np.float64).reshape(-1, 5)


def indeks(s):
    ud, fra = {}, FRA
    for _ in range(600):
        d = hent(f"{A}spot/{s}/15m?from={fra}&to={TIL}"); c = d.get("candles") or []
        for x in c: ud[x["time"] // 1000] = (float(x["open"]), float(x["high"]), float(x["low"]), float(x["close"]))
        if not d.get("more_candles") or not c: break
        fra = max(ud) + 900
    return np.array([[k, *v] for k, v in sorted(ud.items())], np.float64).reshape(-1, 5)


def en(s):
    F = hent(f"https://futures.kraken.com/derivatives/api/v4/historicalfundingrates?symbol={s}").get("rates") or []; f = np.array([(time.mktime(time.strptime(x["timestamp"][:19], "%Y-%m-%dT%H:%M:%S")), float(x.get("relativeFundingRate") or 0) * 100) for x in F]).reshape(-1, 2)
    return s, f[f[:, 0] >= FRA], indeks(s), bog(s)


def main():
    t0 = time.time(); os.makedirs("nyheddata", exist_ok=True); S = sorted(t["symbol"] for t in hent("https://futures.kraken.com/derivatives/api/v3/tickers")["tickers"] if t["symbol"].startswith("PF_") and not t.get("suspended"))[I::N]
    if os.environ.get("KUN"): S = [f"PF_{m}USD" for m in os.environ["KUN"].split(",")]
    with ThreadPoolExecutor(6) as ex: R = list(ex.map(en, S))
    pickle.dump(R, open(f"nyheddata/kraken_rente_{I}.pkl", "wb")); print("KR2 del", I, len(R), "futures, sek", round(time.time() - t0), "| rækker rente/indeks/bud i alt", *(sum(len(r[k]) for r in R) for k in (1, 2, 3)), "| eksempel", R[0][0], R[0][1][-2:].tolist(), "indeks mod midt:", [round(100 * (sum(x[1:3]) / 2 / y[4] - 1), 3) for x, y in zip(R[0][3][-3:], R[0][2][-3:])] if len(R[0][2]) else None, flush=True)


if __name__ == "__main__":
    main()
