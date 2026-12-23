"""Runde 48, del 3: hver enkelt handel på Krakens futures med millisekunder, og Binances futureskurs sekund for sekund, for dagene i DAGE (samme mønter som minutbøgerne). Gemmes kun i Actions' interne cache."""
import glob
import io
import json
import os
import pickle
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
import zlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import date

import numpy as np

H = "https://futures.kraken.com/api/history/v3/market/"; A = "https://data.binance.vision/data/futures/um/daily/aggTrades/"
TYPE = {"Market": 0, "IoC": 1, "Limit": 2, "Post": 3}; STOP = {"BTC", "ETH", "XBT"}; tael = {"kald": 0, "vent": 0, "fejl": 0}


def hent(u):
    for k in range(8):
        try:
            tael["kald"] += 1
            with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}), timeout=60) as r: return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 404: return None
            tael["vent"] += e.code == 429; time.sleep(3 + 4 * k)
        except OSError: time.sleep(2 + 2 * k)
    tael["fejl"] += 1
    return None


MAKS = int(os.environ.get("MAKS", "12"))      # mønter med flere handler end det (12.000 om dagen) er for travle til at have skødesløse handler


def handler(m, dag, maks=MAKS):
    """ms siden midnat, pris, antal, markpris, 1 hvis den hurtige købte ellers -1, den hurtige ordres nummer, dens type, den ventende ordres type"""
    t0 = int(time.mktime(date.fromisoformat(dag).timetuple())) * 1000; ud = []; tok = ""; helt = False
    for _ in range(maks):
        d = hent(f"{H}PF_{m}USD/executions?since={t0}&before={t0 + 86400000}&sort=asc" + (f"&continuationToken={urllib.parse.quote(tok)}" if tok else ""))
        if d is None: break
        for x in d["elements"]:
            e = x["event"]["Execution"]["execution"]; T, M = e["takerOrder"], e["makerOrder"]
            ud.append((e["timestamp"] - t0, float(e["price"]), float(e["quantity"]), float(e["markPrice"] or "nan"), 1 if T["direction"] == "Buy" else -1, zlib.crc32(T["uid"].encode()), TYPE.get(T["orderType"], 9), TYPE.get(M["orderType"], 9)))
        tok = d.get("continuationToken")
        if not tok: helt = True; break
    return np.array(ud, float).reshape(-1, 8), helt


def sek(a):
    """Binances sidste futureskurs ved udgangen af hvert sekund, eller None"""
    import pandas as pd
    m, dag = a
    for s in (m + "USDT", "1000" + m + "USDT"):
        for k in range(3):
            try:
                with urllib.request.urlopen(f"{A}{s}/{s}-aggTrades-{dag}.zip", timeout=120) as r: z = zipfile.ZipFile(io.BytesIO(r.read()))
                d = pd.read_csv(z.open(z.namelist()[0]), header=None, usecols=[1, 5], low_memory=False); d = d[d[5].astype(str).str.isdigit()]
                p, t = d[1].to_numpy(float), d[5].to_numpy(np.int64) // 1000 - int(time.mktime(date.fromisoformat(dag).timetuple())); ok = (t >= 0) & (t < 86400); p, t = p[ok], t[ok]
                if len(p) < 200: return None
                b = np.full(86400, np.nan, np.float32); u = np.r_[np.flatnonzero(np.diff(t)), len(t) - 1]; b[t[u]] = p[u]; i = np.where(np.isnan(b), 0, np.arange(86400)); np.maximum.accumulate(i, out=i); return b[i]
            except urllib.error.HTTPError as e:
                if e.code == 404: break
                time.sleep(2)
            except OSError: time.sleep(2)
    return None


def main():
    t0 = time.time(); dage = os.environ["DAGE"].split(",") if os.environ.get("DAGE") else [f[-14:-4] for f in sorted(glob.glob("revxdata/minut_*.pkl"))]
    for dag in dage:
        if os.path.exists(f"revxdata/handler_{dag}.pkl"): continue
        S = [m for m in sorted(pickle.load(open(f"revxdata/minut_{dag}.pkl", "rb"))) if m not in STOP]
        with ThreadPoolExecutor(8) as ex: K = dict(zip(S, ex.map(lambda m: handler(m, dag), S)))
        S = [m for m in S if K[m][1]]
        with ProcessPoolExecutor(4) as ex: B = dict(zip(S, ex.map(sek, [(m, dag) for m in S])))
        R = {m: (K[m][0], B[m]) for m in S if B[m] is not None and len(K[m][0]) and K[m][1]}; pickle.dump(R, open(f"revxdata/handler_{dag}.pkl", "wb"))
        print("KH", dag, "mønter", len(R), "af", len(S), "| handler", sum(len(v[0]) for v in R.values()), "| for travle:", " ".join(m for m in K if not K[m][1]), "| kald", tael, "| sek", round(time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
