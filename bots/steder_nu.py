"""Runde 51, del 5: hvilke mønter har en evighedsfuture på de børser, en dansker kan bruge, og hvad koster det lige nu at handle 200 og 1.000 dollar? Kun et øjebliksbillede."""
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from .fjern_boers import hent

f = lambda x: float(x or "nan")


def pris(b, usd, ct=1.):
    """snitpris for usd dollar gennem bogens lag [(pris, antal)]"""
    rest, stk = usd, 0.
    for p, q in b:
        v = min(rest, p * q * ct); stk += v / p; rest -= v
        if rest <= 1e-9: return usd / stk
    return float("nan")


def kost(bud, udb, ct=1.):
    """halvt spread i % for 200 og 1.000 dollar"""
    return [round(100 * (pris(udb, u, ct) / pris(bud, u, ct) - 1) / 2, 3) for u in (200, 1000)]


def okx():
    I = {x["instId"]: x for x in hent("https://www.okx.com/api/v5/public/instruments?instType=FUTURES").get("data", []) if "XPERP" in x["instId"]}

    def en(i):
        d = (hent(f"https://www.okx.com/api/v5/market/books?instId={i}&sz=50").get("data") or [{}])[0]; time.sleep(.15)
        return i.split("-")[0], kost([(f(x[0]), f(x[1])) for x in d.get("bids", [])], [(f(x[0]), f(x[1])) for x in d.get("asks", [])], f(I[i]["ctVal"])), time.strftime("%F", time.gmtime(int(I[i]["listTime"]) / 1000))
    with ThreadPoolExecutor(3) as ex: return list(ex.map(en, I))


def kraken():
    T = [x for x in hent("https://futures.kraken.com/derivatives/api/v3/tickers").get("tickers", []) if x.get("symbol", "").startswith("PF_")]

    def en(x):
        o = hent(f"https://futures.kraken.com/derivatives/api/v3/orderbook?symbol={x['symbol']}").get("orderBook") or {}; time.sleep(.1)
        return x["symbol"][3:-3].replace("XBT", "BTC"), kost(sorted([(f(a), f(b)) for a, b in o.get("bids", [])], reverse=True), sorted([(f(a), f(b)) for a, b in o.get("asks", [])])), "-"
    with ThreadPoolExecutor(3) as ex: return list(ex.map(en, T))


def hyper():
    def post(q):
        r = urllib.request.Request("https://api.hyperliquid.xyz/info", data=json.dumps(q).encode(), headers={"Content-Type": "application/json", "User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(r, timeout=30) as h: return json.loads(h.read())
    U = [x["name"] for x in post({"type": "meta"})["universe"] if not x.get("isDelisted")]

    def en(m):
        try: L = post({"type": "l2Book", "coin": m})["levels"]
        except Exception: return m, [float("nan")] * 2, "-"
        time.sleep(.15); return m, kost(*[[(f(x["px"]), f(x["sz"])) for x in s] for s in L]), "-"
    with ThreadPoolExecutor(2) as ex: return list(ex.map(en, U))


def backpack():
    M = [x["symbol"] for x in hent("https://api.backpack.exchange/api/v1/markets") if x.get("marketType") == "PERP"]

    def en(m):
        d = hent(f"https://api.backpack.exchange/api/v1/depth?symbol={m}"); time.sleep(.15)
        return m.split("_")[0], kost(sorted([(f(a), f(b)) for a, b in d.get("bids", [])], reverse=True), sorted([(f(a), f(b)) for a, b in d.get("asks", [])])), "-"
    with ThreadPoolExecutor(3) as ex: return list(ex.map(en, M))


def main():
    for n, g in (("okx", okx), ("kraken", kraken), ("hyperliquid", hyper), ("backpack", backpack)):
        try: R = g()
        except Exception as e: print("SO", n, repr(e)[:200], flush=True); continue
        print("SO", n, len(R), flush=True)
        for m, k, t in R: print("ST", n, m, *k, t)


if __name__ == "__main__":
    main()
