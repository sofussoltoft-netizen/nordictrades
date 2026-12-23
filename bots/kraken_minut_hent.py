"""Runde 46: Krakens ordrebog minut for minut og Binances futureskurs samme minut, alle futures med modpart, for dagene i DAGE. Gemmes kun i Actions' interne cache."""
import os
import pickle
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import numpy as np

from .fjern_boers import hent
from .kraken_rente6 import fil

A = "https://futures.kraken.com/api/charts/v1/"; FELT = [("bid", "bestPrice"), ("ask", "bestPrice"), ("bid", "slippage1k"), ("ask", "slippage1k"), ("bid", "slippage10k"), ("ask", "slippage10k")]
DAGE = os.environ["DAGE"].split(",")


def bog(s, dag):
    t0 = int(time.mktime(date.fromisoformat(dag).timetuple())); ud = np.full((1440, len(FELT)), np.nan); fra = t0; kald = 0
    for _ in range(12):
        r = hent(f"{A}analytics/{s}/orderbook?since={fra}&to={t0 + 86400}&interval=60").get("result") or {}; T = r.get("timestamp") or []; d = r.get("data") or {}; kald += 1
        if not T: break
        for k, (a, b) in enumerate(FELT):
            for t, x in zip(T, d[a].get(b) or []):
                i = (t - t0) // 60
                if 0 <= i < 1440 and x not in (None, ""): ud[i, k] = float(x)
        if not r.get("more") or T[-1] + 60 >= t0 + 86400: break
        fra = T[-1] + 60
    return ud, kald


def bin1(m, dag):
    for s in (m + "USDT", "1000" + m + "USDT"):
        K = fil(f"daily/klines/{s}/1m/{s}-1m-{dag}.zip")
        if K:
            ud = np.full((1440, 2), np.nan); t0 = int(time.mktime(date.fromisoformat(dag).timetuple()))
            for x in K:
                i = (int(x[0]) // 1000 - t0) // 60
                if 0 <= i < 1440: ud[i] = float(x[1]), float(x[4])
            return ud
    return None


def main():
    t0 = time.time(); os.makedirs("revxdata", exist_ok=True); S = sorted(t["symbol"] for t in hent("https://futures.kraken.com/derivatives/api/v3/tickers")["tickers"] if t["symbol"].startswith("PF_") and not t.get("suspended")); n = 0
    for dag in DAGE:
        with ThreadPoolExecutor(16) as ex: B = {s: b for s, b in zip(S, ex.map(lambda s: bin1(s[3:-3], dag), S)) if b is not None}
        with ThreadPoolExecutor(6) as ex: R = {s[3:-3]: (x[0], B[s]) for s, x in zip(B, ex.map(lambda s: bog(s, dag), B)) if np.isfinite(x[0]).any() and (n := n + x[1])}
        pickle.dump(R, open(f"revxdata/minut_{dag}.pkl", "wb")); print("KM", dag, len(B), "med modpart,", len(R), "med ordrebog, minutter med bud i snit", round(np.mean([np.isfinite(v[0][:, 0]).sum() for v in R.values()])), "| kald", n, "| sek", round(time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
