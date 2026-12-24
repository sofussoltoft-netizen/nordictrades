"""Runde 26, pilot: mønter med fast værdi (USDT, USDC, EURC m.fl.) og de fire største mønter på Revolut X. Faste bud koster 0 %, så selv 0,01-0,02 % frem og tilbage mange gange om dagen kunne blive til noget.
Henter alle handler nogle dage og tæller. Kurserne gemmes kun i Actions' interne cache."""
import os
import pickle
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from . import revolutx as rx

MAPPE = "revxdata"; os.makedirs(MAPPE, exist_ok=True); t0 = time.time(); DAGE = os.environ.get("DAGE", "2026-12-10,2026-12-17").split(","); STORE = ("BTC", "ETH", "SOL", "XRP"); STABIL = {"USDC", "USDT", "EURC", "EUR", "USD", "GBP", "PYUSD", "USDS", "DAI", "RLUSD", "USDG", "PAXG", "XAUT"}
P = rx.revolut("/configuration/pairs"); P = P.get("data", P); r = rx.revolut("/tickers"); r = r.get("data", r) if isinstance(r, dict) else r; T = {x["symbol"].replace("-", "/"): x for x in r}
par = {p: v for p, v in P.items() if p.split("/")[0] in STABIL or p.split("/")[0] in STORE}; print("SB", len(par), "par", flush=True)
for p, v in sorted(par.items(), key=lambda x: -float(T.get(x[0], {}).get("quote_volume_24h") or 0)):
    x = T.get(p, {}); b, a = float(x.get("bid") or "nan"), float(x.get("ask") or "nan"); print("SB par %-10s trin %-10s bud %-12s udbud %-12s spread %.4f%% omsat 24 t %.0f" % (p, v["quote_step"], x.get("bid"), x.get("ask"), 100 * (a / b - 1), float(x.get("quote_volume_24h") or 0)), flush=True)
L = [p for p in par if p.split("/")[0] in STABIL] if not os.environ.get("PAR") else os.environ["PAR"].split(","); B = {}
for dag in DAGE:
    f = f"{MAPPE}/s{dag}.pkl"
    if os.path.exists(f): continue
    H = {p: rx.handler(p, dag, int(os.environ.get("SIDER", "60"))) for p in L}
    if not os.environ.get("UDENREF"):
        with ThreadPoolExecutor(3) as ex: B = {m: b for m, b in zip(("EUR", "USDC"), ex.map(lambda m: rx.binance(m, dag), ("EUR", "USDC"))) if b is not None}
    pickle.dump((H, B, {p: float(P[p]["quote_step"]) for p in L}), open(f, "wb")); print("SB", dag, "| sek.", round(time.time() - t0), flush=True)
    for p, x in sorted(H.items(), key=lambda z: -len(z[1])):
        if len(x) < 5: continue
        k, s = x[x[:, 3] > 0], x[x[:, 3] < 0]; tr = float(P[p]["quote_step"]); d = np.diff(x[:, 1]); n = [np.sum(np.abs(np.diff(np.round(np.log(x[:, 1]) / g))) > 0) for g in (1e-4, 2e-4, 5e-4)]
        print("SB %s %-10s %5d handler fra kl. %.1f, omsat %9.0f, køb %3.0f%%, kurs 1/50/99 %%: %.5f %.5f %.5f, køb mod salg (median pr. time) %+.4f%%, skift på 0,01/0,02/0,05 %%: %d %d %d" % (
            dag, p, len(x), x[0, 0] / 3600, (x[:, 1] * x[:, 2]).sum(), 100 * len(k) / len(x), *np.percentile(x[:, 1], (1, 50, 99)), 100 * np.nanmedian([np.median(k[k[:, 0] // 3600 == h, 1]) / np.median(s[s[:, 0] // 3600 == h, 1]) - 1 for h in range(24) if (k[:, 0] // 3600 == h).any() and (s[:, 0] // 3600 == h).any()] or [np.nan]), *n), flush=True)
