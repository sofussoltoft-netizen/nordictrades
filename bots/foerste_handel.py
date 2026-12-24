"""Første rigtige handel for meldings-botten, 24. dec. 2026: findes de otte mønter virkelig ikke på Kraken og OKX, og er SAGA regnet rigtigt? Skriver kun procenter."""
import json
import time
import urllib.parse
import urllib.request

T = 1798084808; IND, SLUT = T + 3600, T + 32400
M = ["BB", "JOE", "MANTRA", "RVN", "SAGA", "STRAX", "TNSR", "WAXP"]
SALG, KOEB = .01097, .01137


def hent(u, **q):
    u += "?" + urllib.parse.urlencode(q) if q else ""
    for k in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}), timeout=30) as r: return json.loads(r.read())
        except Exception as e: fejl = repr(e)[:120]; time.sleep(2 * 2 ** k)
    print("FH fejl", u[:90], fejl); return {}


def main():
    I = hent("https://futures.kraken.com/derivatives/api/v3/instruments").get("instruments", []); S = {x["symbol"].upper(): x for x in I}
    print("FH Kraken futures i alt", len(S), "| evige (PF_)", sum(s.startswith("PF_") for s in S))
    for typ in ("FUTURES", "SWAP"):
        O = [x["instId"] for x in hent("https://www.okx.com/api/v5/public/instruments", instType=typ).get("data", [])]
        print("FH OKX", typ, len(O), "| X-Perps", sum("XPERP" in o for o in O), "| vores mønter:", {m: [o for o in O if o.split("-")[0].split("_")[0] == m] for m in M})
    for m in M:
        s = [f"{k}{'' if x.get('tradeable') else ' (ikke åben)'}" for k, x in S.items() if m in k.replace("USD", "").split("_")[-1:][0:1] or k == f"PF_{m}USD"]
        a = hent("https://data-api.binance.vision/api/v3/klines", symbol=m + "USDT", interval="1m", startTime=T * 1000 // 60000 * 60000, limit=1); b, c = (hent("https://data-api.binance.vision/api/v3/klines", symbol=m + "USDT", interval="1m", startTime=t * 1000 // 60000 * 60000, limit=1) for t in (IND, SLUT))
        f = lambda x: float(x[0][1]) if x else float("nan")
        print(f"FH {m:7s} på Kraken: {s or 'nej'} | Binance: første time {100 * (f(b) / f(a) - 1):+.1f} %, i de otte timer {100 * (f(c) / f(b) - 1):+.1f} %")
    for navn, t, vores in (("salget", IND, SALG), ("købet", SLUT, KOEB)):
        r = hent("https://futures.kraken.com/api/charts/v1/analytics/PF_SAGAUSD/orderbook", since=t - 300, to=t + 1800, interval=60).get("result", {}); d = r.get("data", {}); tt = r.get("timestamp", [])
        L = [(int(u) - t, 100 * (1 - float(x) / float(y)), 100 * (float(x) / vores - 1), 100 * (float(y) / vores - 1)) for u, x, y in zip(tt, d.get("bid", {}).get("slippage1k", []), d.get("ask", {}).get("slippage1k", [])) if x and y]
        print("FH SAGA ved", navn, "| minutter:", len(L), "| sek. fra tidspunktet, spread %, salgspris og købspris mod vores i %:", [tuple(round(z, 2) for z in l) for l in L if -120 <= l[0] <= 300])
        c = hent(f"https://futures.kraken.com/api/charts/v1/trade/PF_SAGAUSD/1m", **{"from": t - 1800, "to": t + 1800}).get("candles", [])
        V = [x for x in c if float(x.get("volume", 0)) > 0]
        print("FH andres handler på Kraken en halv time før og efter", navn, ":", len(V), "minutter med handel | nærmeste mod vores pris:", sorted([(abs(x["time"] // 1000 - t), round(100 * (float(x["close"]) / vores - 1), 2)) for x in V])[:4])
    k = hent("https://futures.kraken.com/api/charts/v1/mark/PF_SAGAUSD/1h", **{"from": IND - 3600, "to": SLUT}).get("candles", [])
    print("FH SAGA time for time mod salgsprisen i %:", [round(100 * (float(x["close"]) / SALG - 1), 1) for x in k])
    R = hent("https://futures.kraken.com/derivatives/api/v4/historicalfundingrates", symbol="PF_SAGAUSD").get("rates", [])
    from datetime import datetime
    u = [(datetime.fromisoformat(x["timestamp"].replace("Z", "+00:00")).timestamp(), float(x.get("relativeFundingRate") or 0)) for x in R]
    print("FH rente i de otte timer %:", round(100 * sum(r for t, r in u if 1798088460 < t <= 1798117260), 4), "antal", sum(1798088460 < t <= 1798117260 for t, _ in u))


if __name__ == "__main__": main()
