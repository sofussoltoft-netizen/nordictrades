"""Runde 45, del 2: hent alt om Krakens evighedsfutures for 2025-26 til Actions' interne cache: rente hver time, forskel til indeks og de bedste bud (inkl. pris ved 1.000 dollar) hvert 5. minut. DEL=i/n deler arbejdet."""
import os
import pickle
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .fjern_boers import hent

A = "https://futures.kraken.com/api/charts/v1/analytics/"
I, N = map(int, os.environ.get("DEL", "0/1").split("/")); FRA, TIL = (int(time.mktime(time.strptime(os.environ.get(k, d), "%Y-%m-%d"))) for k, d in (("FRA", "2026-01-01"), ("TIL", "2026-12-23"))); SKRIDT = int(os.environ.get("SKRIDT", 300))


def serie(s, slags, felter, fra, til, skridt):
    ud = {}
    for _ in range(400):
        r = hent(f"{A}{s}/{slags}?since={fra}&to={til}&interval={skridt}").get("result") or {}; T = r.get("timestamp") or []; d = r.get("data") or {}
        if not T: break
        K = [[float(x) if x not in (None, "") else np.nan for x in (d[a][b] if b else d[a])] for a, b in felter]
        for x in zip(T, *K): ud[x[0]] = x
        if not r.get("more") or T[-1] + skridt >= til: break
        fra = T[-1] + skridt
    return np.array([ud[k] for k in sorted(ud)], np.float64).reshape(-1, 1 + len(felter))


def en(s):
    F = hent(f"https://futures.kraken.com/derivatives/api/v4/historicalfundingrates?symbol={s}").get("rates") or []; f = np.array([(time.mktime(time.strptime(x["timestamp"][:19], "%Y-%m-%dT%H:%M:%S")), float(x.get("relativeFundingRate") or 0) * 100, float(x.get("fundingRate") or 0)) for x in F if x["timestamp"][:10] >= time.strftime("%Y-%m-%d", time.gmtime(FRA))]).reshape(-1, 3)
    return s, f, serie(s, "future-basis", [("basis", None)], FRA, TIL, 3600), serie(s, "orderbook", [("bid", "bestPrice"), ("ask", "bestPrice"), ("bid", "slippage1k"), ("ask", "slippage1k")], FRA, TIL, SKRIDT)


def main():
    t0 = time.time(); os.makedirs("nyheddata", exist_ok=True); S = sorted(t["symbol"] for t in hent("https://futures.kraken.com/derivatives/api/v3/tickers")["tickers"] if t["symbol"].startswith("PF_") and not t.get("suspended"))[I::N]
    if os.environ.get("KUN"): S = [f"PF_{m}USD" for m in os.environ["KUN"].split(",")]
    with ThreadPoolExecutor(5) as ex: R = list(ex.map(en, S))
    pickle.dump(R, open(f"nyheddata/kraken_rente_{I}.pkl", "wb")); print("KR2 del", I, len(R), "futures, sek", round(time.time() - t0), "| rækker rente/forskel/bud i alt", *(sum(len(r[k]) for r in R) for k in (1, 2, 3)), "| eksempel", R[0][0], R[0][1][-2:].tolist(), R[0][2][-2:].tolist(), [round(float(x[4] / x[3] - 1) * 100, 3) for x in R[0][3][-2:]], flush=True)


if __name__ == "__main__":
    main()
