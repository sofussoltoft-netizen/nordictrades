"""Runde 34, pilot: hvilke børser har en god kurs på de mønter, der findes på Revolut X, men ikke som almindelig mønt på Binance? Bruges som målestok for glemte bud i stedet for Binance.
Henter alle kurser i nogle minutter og tæller: hvor mange mønter, hvor stort spread, og hvor tit flytter kursen sig. Kun samlede tal og navne skrives ud."""
import json
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from . import revolutx as rx

MIN = float(os.environ.get("MIN", "6"))


def j(u, data=None):
    with urllib.request.urlopen(urllib.request.Request(u, data=data, headers={"User-Agent": "Mozilla/5.0", "Content-Type": "application/json"}), timeout=10) as r: return json.load(r)


def f(x): return float(x or "nan")


KILDER = {
    "binance": lambda: {x["symbol"][:-4]: (f(x["bidPrice"]), f(x["askPrice"])) for x in j("https://data-api.binance.vision/api/v3/ticker/bookTicker") if x["symbol"].endswith("USDT")},
    "binance-fut": lambda: {x["symbol"][:-4]: (f(x["bidPrice"]), f(x["askPrice"])) for x in j("https://fapi.binance.com/fapi/v1/ticker/bookTicker") if x["symbol"].endswith("USDT")},
    "kucoin": lambda: {x["symbol"][:-5]: (f(x["buy"]), f(x["sell"])) for x in j("https://api.kucoin.com/api/v1/market/allTickers")["data"]["ticker"] if x["symbol"].endswith("-USDT")},
    "gate": lambda: {x["currency_pair"][:-5]: (f(x["highest_bid"]), f(x["lowest_ask"])) for x in j("https://api.gateio.ws/api/v4/spot/tickers") if x["currency_pair"].endswith("_USDT")},
    "gate-fut": lambda: {x["contract"][:-5]: (f(x["highest_bid"]), f(x["lowest_ask"])) for x in j("https://api.gateio.ws/api/v4/futures/usdt/tickers") if x["contract"].endswith("_USDT")},
    "okx": lambda: {x["instId"][:-5]: (f(x["bidPx"]), f(x["askPx"])) for x in j("https://www.okx.com/api/v5/market/tickers?instType=SPOT")["data"] if x["instId"].endswith("-USDT")},
    "okx-swap": lambda: {x["instId"][:-10]: (f(x["bidPx"]), f(x["askPx"])) for x in j("https://www.okx.com/api/v5/market/tickers?instType=SWAP")["data"] if x["instId"].endswith("-USDT-SWAP")},
    "bitget": lambda: {x["symbol"][:-4]: (f(x["bidPr"]), f(x["askPr"])) for x in j("https://api.bitget.com/api/v2/spot/market/tickers")["data"] if x["symbol"].endswith("USDT")},
    "mexc": lambda: {x["symbol"][:-4]: (f(x["bidPrice"]), f(x["askPrice"])) for x in j("https://api.mexc.com/api/v3/ticker/bookTicker") if x["symbol"].endswith("USDT")},
    "bybit": lambda: {x["symbol"][:-4]: (f(x["bid1Price"]), f(x["ask1Price"])) for x in j("https://api.bybit.com/v5/market/tickers?category=spot")["result"]["list"] if x["symbol"].endswith("USDT")},
    "kraken": lambda: {k[:-4]: (f(x["bid"]), f(x["ask"])) for k, x in ((v["symbol"], v) for v in j("https://futures.kraken.com/derivatives/api/v3/tickers")["tickers"] if v.get("symbol", "").startswith("PF_") and v.get("bid")) for k in [k[3:].replace("USD", "    ")]},
    "hyperliquid": lambda: {k: (f(v), f(v)) for k, v in j("https://api.hyperliquid.xyz/info", b'{"type":"allMids"}').items() if not k.startswith("@")},
    "coinbase": lambda: {p[:-4]: (f(x["price"]) , f(x["price"])) for p, x in ((x["product_id"], x) for x in j("https://api.coinbase.com/api/v3/brokerage/market/products")["products"]) if p.endswith("-USD")},
}


def main():
    P = rx.revolut("/configuration/pairs"); P = P.get("data", P); r = rx.revolut("/tickers"); r = r.get("data", r) if isinstance(r, dict) else r
    oms = {}; spread = {}
    for x in r:
        p = x["symbol"].replace("-", "/")
        if p in P and p.split("/")[-1] in ("USD", "EUR"): m = p.split("/")[0]; oms[m] = oms.get(m, 0) + float(x.get("quote_volume_24h") or 0); spread[m] = min(spread.get(m, 9), f(x.get("ask")) / f(x.get("bid")) - 1)
    ex = ThreadPoolExecutor(len(KILDER)); S = {k: [] for k in KILDER}; fejl = {}; tid = {k: [] for k in KILDER}

    def en(k):
        a = time.time()
        try: v = KILDER[k](); S[k].append(v); tid[k].append(time.time() - a)
        except Exception as e: fejl[k] = repr(e)[:120]
    t0 = time.time()
    while time.time() < t0 + 60 * MIN: a = time.time(); [*ex.map(en, [k for k in KILDER if k not in fejl or S[k]])]; time.sleep(max(0, a + 2 - time.time()))
    print("RP fejl:", fejl); print("RP svar og sekunder pr. svar:", {k: (len(S[k]), round(float(np.median(tid[k])), 2)) for k in S if S[k]})
    bi = {m for m, (b, a) in S["binance"][-1].items() if b > 0 and a / b - 1 <= .005} if S["binance"] else set(); uden = sorted((m for m in oms if m not in bi and m not in rx.UDELADT), key=lambda m: -oms[m]); print("RP mønter på Revolut X:", len(oms), "| uden god kurs på Binance:", len(uden), "| omsætning 24 t, samlet:", round(sum(oms.values())), "heraf uden Binance", round(sum(oms[m] for m in uden)))
    def maal(k, m):
        x = np.array([v[m] for v in S[k] if m in v]); g = x[(x > 0).all(1)] if len(x) else x
        if len(g) < 10: return None
        mid = g.mean(1); return float(np.median(g[:, 1] / g[:, 0] - 1)), float((np.diff(mid) != 0).mean())
    D = {k: {m: v for m in uden if (v := maal(k, m))} for k in S if S[k]}
    for k, d in D.items(): n = sum(s <= .005 for s, _ in d.values()); print("RP %-12s dækker %3d af %d, %3d med højst 0,5 %% spread | median spread %.2f%% | flytter sig i %.0f%% af målingerne" % (k, len(d), len(uden), n, 100 * np.median([s for s, _ in d.values()]) if d else np.nan, 100 * np.median([b for _, b in d.values()]) if d else np.nan), flush=True)
    for m in uden[:70]: print("RP %-9s omsat 24 t %9.0f USD, spread på Revolut X %.2f%% | %s" % (m, oms[m], 100 * spread.get(m, np.nan), " ".join("%s %.2f%%/%.0f" % (k, 100 * d[m][0], 100 * d[m][1]) for k, d in D.items() if m in d)), flush=True)


if __name__ == "__main__":
    main()
