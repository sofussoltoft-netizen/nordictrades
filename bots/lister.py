"""Runde 24: hvilke kryptofutures kan danskere handle på OKX X-Perps og Kraken, hvor længe har de været der, hvad er renten lige nu, og hvor stort er spreadet? Åbne data, ingen kurser gemmes."""
import json
import time
import urllib.request


def get(u):
    for k in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"}), timeout=30) as r:
                return json.load(r)
        except OSError as e:
            fejl = e; time.sleep(2 + 2 * k)
    raise RuntimeError(f"{u[:120]} {fejl!r}")


t = lambda ms: time.strftime("%Y-%m-%d", time.gmtime(int(ms) / 1000)) if ms else "?"
I = [i for i in get("https://www.okx.com/api/v5/public/instruments?instType=FUTURES")["data"] if "XPERP" in i["instId"]]; T = {x["instId"]: x for x in get("https://www.okx.com/api/v5/market/tickers?instType=FUTURES")["data"]}
print("LI okx", len(I), json.dumps(I[0]))
print("LI okxliste", " ".join(f'{i["instId"].split("-")[0]}:{t(i["listTime"])}:{i.get("instCategory")}:{(float(T[i["instId"]]["askPx"]) / float(T[i["instId"]]["bidPx"]) - 1) * 1e4:.1f}:{float(T[i["instId"]]["volCcy24h"]) * float(T[i["instId"]]["last"]):.0f}' for i in I if i["instId"] in T and float(T[i["instId"]].get("bidPx") or 0) > 0))
for i in I[:3] + [x for x in I if x["instId"].startswith(("INIT", "TRB", "ORCA"))][:3]:
    try: print("LI okxrente", i["instId"], json.dumps(get("https://www.okx.com/api/v5/public/funding-rate?instId=" + i["instId"])["data"]), "| historik", [(time.strftime("%m-%d %H:%M", time.gmtime(int(x["fundingTime"]) / 1000)), x["realizedRate"] or x["fundingRate"]) for x in get("https://www.okx.com/api/v5/public/funding-rate-history?limit=8&instId=" + i["instId"])["data"]])
    except Exception as e: print("LI okxrente", i["instId"], repr(e)[:200])
K = [x for x in get("https://futures.kraken.com/derivatives/api/v3/tickers")["tickers"] if x["symbol"].startswith("PF_")]
print("LI kraken", len(K), json.dumps(K[0]))
D = {x["symbol"]: x for x in get("https://futures.kraken.com/derivatives/api/v3/instruments")["instruments"]}
print("LI krakenliste", " ".join(f'{x["symbol"][3:-3]}:{(D.get(x["symbol"], {}).get("openingDate") or "?")[:10]}:{(float(x["ask"]) / float(x["bid"]) - 1) * 1e4:.1f}:{float(x.get("volumeQuote") or 0):.0f}' for x in K if float(x.get("bid") or 0) > 0))
P = get("https://revx.revolut.com/api/1.0/public/configuration/pairs?region=EEA"); P = P.get("data", P); print("LI revx", " ".join(sorted({p.split("/")[0] for p in P if p.split("/")[-1] in ("USD", "EUR")})))
