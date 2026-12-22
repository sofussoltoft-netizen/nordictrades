"""Runde 18: glemte bud på evighedsfutures, som danskere kan handle: OKX X-Perps (egen ordrebog for Europa) og Kraken. Gebyr 0,02 % på faste bud og 0,05 % på øjeblikkelige, og man kan også gå kort.
Henter alle handler for de mest handlede mønter (uden de fire største) på udvalgte dage og Binances kurser i de samme sekunder. Kun Actions' interne cache.
BOERS=okx|kraken DAGE=dag,dag,... ANTAL=60"""
import json
import os
import pickle
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from . import revolutx as rx

BOERS, DAGE, ANTAL = os.environ["BOERS"], os.environ["DAGE"].split(","), int(os.environ.get("ANTAL", "60"))
UDELADT = rx.UDELADT | {"XBT", "FDUSD", "TUSD", "USDE", "USD1"}
naeste = [0.]


def hent(u, pause):
    for forsoeg in range(8):
        time.sleep(max(0, naeste[0] - time.time())); naeste[0] = time.time() + pause
        try:
            with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"}), timeout=30) as r:
                return json.load(r), r.headers
        except urllib.error.HTTPError as e:
            if e.code != 429 and e.code < 500:
                raise RuntimeError(f"{e.code} {u[:150]} {e.read()[:200]}")
        except OSError:
            pass
        time.sleep(1 + 2 * forsoeg)
    raise RuntimeError("svarer ikke " + u[:150])


def okx_liste():
    """{mønt: (instId, mønter pr. kontrakt, omsætning i dag)}"""
    I = hent("https://www.okx.com/api/v5/public/instruments?instType=FUTURES", .2)[0]["data"]
    X = [i for i in I if "XPERP" in i["instId"] or i.get("ruleType") == "xperp"]
    print("EV okx", len(X), "x-perps, eksempel", {k: X[0].get(k) for k in ("instId", "ctVal", "ctMult", "ctValCcy", "settleCcy", "tickSz", "lotSz", "minSz", "lever", "instCategory", "listTime")} if X else None, flush=True)
    T = {t["instId"]: float(t["volCcy24h"] or 0) * float(t["last"] or 0) for t in hent("https://www.okx.com/api/v5/market/tickers?instType=FUTURES", .2)[0]["data"]}
    kat = {}
    for i in X:
        kat.setdefault(i.get("instCategory"), []).append(T.get(i["instId"], 0))
    print("EV okx handel det seneste døgn i USD pr. gruppe (1 krypto, 3 aktier, 4 råvarer):", {k: (len(v), round(sum(v)), round(float(np.median(v)))) for k, v in kat.items()}, flush=True)
    return {i["instId"].split("-")[0]: (i["instId"], float(i["ctVal"]) * float(i.get("ctMult") or 1), T.get(i["instId"], 0)) for i in X if i.get("instCategory") in ("1", None, "")}


def okx(inst, stk, dag):
    ud, efter, fra = [], rx.ms(dag) + rx.S * 1000, rx.ms(dag); q = dict(instId=inst, type=2, after=efter, limit=100)
    for _ in range(600):
        d = hent("https://www.okx.com/api/v5/market/history-trades?" + urllib.parse.urlencode(q), .105)[0]["data"]
        if not d:
            break
        ud += [((int(x["ts"]) - fra) / 1000, float(x["px"]), float(x["sz"]) * stk, 1 if x["side"] == "buy" else -1) for x in d if int(x["ts"]) >= fra]
        if int(d[-1]["ts"]) < fra:
            break
        q = dict(instId=inst, type=1, after=d[-1]["tradeId"], limit=100)
    return ud


def kraken_liste():
    T = hent("https://futures.kraken.com/derivatives/api/v3/tickers", .5)[0]["tickers"]
    L = {t["symbol"][3:-3]: (t["symbol"], 1., float(t.get("volumeQuote") or 0)) for t in T if t["symbol"].startswith("PF_") and t["symbol"].endswith("USD") and not t.get("suspended")}
    print("EV kraken", len(L), "evighedsfutures, handel det seneste døgn i USD: i alt %.0f, median %.0f" % (sum(v[2] for v in L.values()), np.median([v[2] for v in L.values()])), flush=True)
    return L


def kraken(inst, stk, dag):
    ud, fra, q = [], rx.ms(dag), dict(since=rx.ms(dag), before=rx.ms(dag) + rx.S * 1000 - 1, sort="asc", count=1000)
    for _ in range(100):
        r, h = hent(f"https://futures.kraken.com/api/history/v3/market/{inst}/executions?" + urllib.parse.urlencode(q), .5)
        for e in r.get("elements", []):
            x = e["event"].get("Execution", {}).get("execution")
            if x:
                ud.append(((e["timestamp"] - fra) / 1000, float(x["price"]), float(x["quantity"]), {"Buy": 1, "Sell": -1}.get(x["takerOrder"].get("direction"), 0)))
        q["continuation_token"] = r.get("continuationToken") or h.get("Next-Continuation-Token")
        if not q["continuation_token"] or not r.get("elements"):
            break
    return [x for x in ud if x[3]]


def main():
    t0 = time.time(); os.makedirs("revxdata", exist_ok=True); L = {"okx": okx_liste, "kraken": kraken_liste}[BOERS](); f = {"okx": okx, "kraken": kraken}[BOERS]
    for dag in DAGE:
        R = [m for m in sorted(L, key=lambda m: -L[m][2]) if m not in UDELADT]
        with ThreadPoolExecutor(8) as ex:
            R = [m for m, ok in zip(R, ex.map(lambda m: rx.findes(m, dag), R)) if ok][:ANTAL]
        H = {}
        for m in R:
            try:
                x = f(*L[m][:2], dag)
            except RuntimeError as e:
                print("EV", m, str(e)[:200], flush=True); continue
            if x:
                H[m + "/USD"] = np.array(sorted(x))
        with ThreadPoolExecutor(4) as ex:
            B = dict(zip([*R, "EUR"], ex.map(lambda m: rx.binance(m, dag), [*R, "EUR"])))
        B = {m: b for m, b in B.items() if b is not None}
        pickle.dump(H, open(f"revxdata/{BOERS}-{dag}.pkl", "wb")); pickle.dump(B, open(f"revxdata/m-{BOERS}-{dag}.pkl", "wb"))
        n = sorted(len(x) for x in H.values()); u = sorted((x[:, 1] * x[:, 2]).sum() for x in H.values())
        print("EV", BOERS, dag, len(H), "mønter,", sum(n), "handler (median %d pr. mønt), omsat median %.0f USD, i alt %.0f | sek." % (np.median(n), np.median(u), sum(u)), round(time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
