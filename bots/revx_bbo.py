"""Runde 13, del 9: optager bedste bud og udbud på alle par på Revolut X hvert sekund sammen med Binances bud og udbud, og henter bagefter alle handler i samme tidsrum.
Så kan vi se, om forældede bud bliver ramt af andre, hvor længe de får lov at ligge, og hvad vores egne bud ville have fået."""
import json
import os
import threading
import time
import urllib.parse
import urllib.request

import numpy as np
from .revx import get

MIN, NHENT = float(os.environ.get("MIN", 100)), int(os.environ.get("NHENT", 90))
BI = "https://data-api.binance.vision/api/v3/ticker/bookTicker"


def bget(symboler=None):
    u = BI + ("?" + urllib.parse.urlencode({"symbols": json.dumps(symboler, separators=(",", ":"))}) if symboler else "")
    with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}), timeout=10) as r:
        return json.load(r)


def main():
    os.makedirs("revxdata", exist_ok=True)
    T = get("/1.0/public/tickers", region="EEA")
    T = T.get("data", T)
    print("BBO eksempel", json.dumps(T[0])[:300], flush=True)
    par = sorted(x["symbol"].replace("-", "/") for x in T)
    alle = {x["symbol"] for x in bget()}
    bi = sorted({p.split("/")[0] + "USDT" for p in par} & alle) + ["EURUSDT"]
    ip, ib = {p: i for i, p in enumerate(par)}, {p: i for i, p in enumerate(bi)}
    print("BBO", len(par), "par,", len(bi), "på Binance", flush=True)
    t0, slut = time.time(), time.time() + MIN * 60
    RX, BX, fejl = [], [], [0, 0]

    def binance():
        dele = [bi[i:i + 90] for i in range(0, len(bi), 90)]
        while time.time() < slut:
            a = time.time()
            try:
                v = np.full((len(bi), 2), np.nan)
                for d in dele:
                    for x in bget(d):
                        v[ib[x["symbol"]]] = float(x["bidPrice"]), float(x["askPrice"])
                BX.append(((a + time.time()) / 2, v))
            except Exception as e:
                fejl[1] += 1
                if fejl[1] < 5:
                    print("FEJL binance", repr(e)[:200], flush=True)
            time.sleep(max(0, a + 1 - time.time()))
    tr = threading.Thread(target=binance, daemon=True); tr.start()
    while time.time() < slut:
        try:
            a = time.time(); r = get("/1.0/public/tickers", region="EEA"); b = time.time()
            v = np.full((len(par), 2), np.nan)
            for x in r.get("data", r):
                i = ip.get(x["symbol"].replace("-", "/"))
                if i is not None:
                    v[i] = float(x.get("bid") or np.nan), float(x.get("ask") or np.nan)
            RX.append((a, b, float((r.get("metadata") or {}).get("timestamp", 0)) / 1000 if isinstance(r, dict) else 0., v))
        except Exception as e:
            fejl[0] += 1
            if fejl[0] < 5:
                print("FEJL revx", repr(e)[:200], flush=True)
    tr.join(30)
    t1 = time.time()
    rt = np.array([x[:3] for x in RX]); rv = np.array([x[3] for x in RX]); bt = np.array([x[0] for x in BX]); bv = np.array([x[1] for x in BX])
    skift = (np.diff(rv[:, :, 0], axis=0) != 0).mean(0)
    print("BBO billeder", len(rt), len(bt), "fejl", fejl, "| svartid", round(float(np.median(rt[:, 1] - rt[:, 0])), 3), "alder", round(float(np.median(rt[:, 1] - rt[:, 2])), 3),
          "| bud skifter i %.0f%% af sekunderne (median over par), BTC %.0f%%" % (100 * np.median(skift), 100 * skift[ip["BTC/USD"]]), flush=True)
    sp = np.nanmedian((rv[:, :, 1] - rv[:, :, 0]) / rv[:, :, 0], axis=0)
    # de par, der har noget at tjene på: findes på Binance, og spreadet er mellem 0,03 og 4 %
    kand = [p for p in par if p.split("/")[0] + "USDT" in ib and p.split("/")[1] in ("USD", "EUR") and .0003 < sp[ip[p]] < .04]
    q, n = dict(region="EEA", start_date=int(t0 * 1000), end_date=int(t1 * 1000), limit=100), 0
    H = {}
    while n < 2500:
        r = get("/1.0/public/trades/all", **q); n += 1
        for x in r.get("data", []):
            H.setdefault(x["symbol"].replace("-", "/"), []).append((x["timestamp"] / 1000, float(x["price"]), float(x["quantity"]), 1 if x["side"] == "buy" else -1))
        cur = (r.get("metadata") or {}).get("next_cursor")
        if not cur:
            break
        q["cursor"] = cur
    H = {p: np.array(sorted(v)) for p, v in H.items()}
    np.savez_compressed(f"revxdata/bbo{int(t0)}.npz", rt=rt, rv=rv, bt=bt, bv=bv, par=np.array(par), bi=np.array(bi), hp=np.array(list(H), dtype=str), **{f"h{i}": v for i, v in enumerate(H.values())})
    print("BBO handler", sum(map(len, H.values())), "i", len(H), "par,", n, "kald | kandidater med spread 0,03-4 %:", len(kand), flush=True)


if __name__ == "__main__":
    main()
