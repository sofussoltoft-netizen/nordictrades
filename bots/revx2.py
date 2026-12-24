"""Runde 13, del 2: hvad tjener den, der stiller faste bud på Revolut X (0 % i gebyr)? Rigtige handler fra Revolut X sammenholdt med Binances kurs sekund for sekund.
Et bud regnes kun som handlet, når en anden handlede til en dårligere kurs, så vores bud må have stået forrest. Gemmes kun i Actions' interne cache."""
import csv
import io
import os
import pickle
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import numpy as np
from .revx import get

DAGE = os.environ.get("DAGE", "2026-12-15,2026-11-18").split(",")
ANTAL = int(os.environ.get("ANTAL", "50"))
STABIL = {"USDC", "USDT", "EURC", "EUR", "USD", "GBP", "PYUSD", "USDS", "DAI", "RLUSD", "USDG", "PAXG", "XAUT"}
S = 86400


def binance(sym, dag):
    """Slutkurs pr. sekund (NaN før første handel)."""
    try:
        with urllib.request.urlopen(f"https://data.binance.vision/data/spot/daily/klines/{sym}/1s/{sym}-1s-{dag}.zip", timeout=60) as r:
            z = zipfile.ZipFile(io.BytesIO(r.read()))
    except Exception:
        return None
    a = np.full(S, np.nan, np.float64)
    t0 = datetime.fromisoformat(dag).replace(tzinfo=timezone.utc).timestamp()
    for x in csv.reader(io.TextIOWrapper(z.open(z.namelist()[0]))):
        if x[0][0].isdigit():
            t = float(x[0]); t = t / 1e6 if t > 1e14 else t / 1e3
            k = int(t - t0)
            if 0 <= k < S:
                a[k] = float(x[4])
    k = np.where(np.isnan(a), 0, np.arange(S)); np.maximum.accumulate(k, out=k)
    return a[k]


def tape(sym, dag):
    t0 = int(datetime.fromisoformat(dag).replace(tzinfo=timezone.utc).timestamp() * 1000)
    q, ud = dict(region="EEA", symbol=sym, start_date=t0, end_date=t0 + 86399_999, limit=100), []
    while True:
        r = get("/1.0/public/trades/all", **q)
        ud += [(x["timestamp"] / 1000 - t0 / 1000, float(x["price"]), float(x["quantity"]), 1 if x["side"] == "buy" else -1) for x in r.get("data", [])]
        c = (r.get("metadata") or {}).get("next_cursor")
        if not c or not r.get("data"):
            return np.array(sorted(ud)) if ud else np.zeros((0, 4))
        q["cursor"] = c


def main():
    os.makedirs("revxdata", exist_ok=True)
    T = get("/1.0/public/tickers", region="EEA")["data"]
    T = [(float(x["quote_volume_24h"] or 0), x["symbol"], 200 * (float(x["ask"]) - float(x["bid"])) / (float(x["ask"]) + float(x["bid"]))) for x in T if x["bid"] and x["ask"]]
    T = [x for x in sorted(T, reverse=True) if x[1].split("/")[0] not in STABIL and x[1].split("/")[1] in ("USD", "EUR")]
    for dag in DAGE:
        f = f"revxdata/{dag}.pkl"
        D = pickle.load(open(f, "rb")) if os.path.exists(f) else {}
        t1 = time.time()
        with ThreadPoolExecutor(6) as ex:
            navne = [x[1] for x in T]
            baser = list(dict.fromkeys(s.split("/")[0] for s in navne))[:ANTAL * 2]
            B = dict(zip(baser, ex.map(lambda b: binance(b + "USDT", dag), baser)))
            B["EUR"] = binance("EURUSDT", dag)
        navne = [s for s in navne if B.get(s.split("/")[0]) is not None][:ANTAL]
        for s in navne:
            if s not in D:
                D[s] = tape(s, dag)
        pickle.dump(D, open(f, "wb"))
        pickle.dump({k: v.astype(np.float64) for k, v in B.items() if v is not None}, open(f"revxdata/b{dag}.pkl", "wb"))
        print(dag, len(navne), "par,", sum(map(len, D.values())), "handler, tid", round(time.time() - t1), flush=True)
    analyse()


def fair(D, B, s):
    """Binances kurs omregnet til parrets valuta. Forskellen mellem USDT og dollar findes af de fire største par."""
    b, q = s.split("/")
    return B[b] / (B["EUR"] if q == "EUR" else 1.)


def basis(D, B, q):
    x = [(t, p / fair(D, B, f"{b}/{q}")[int(t)]) for b in ("BTC", "ETH", "SOL", "XRP") if f"{b}/{q}" in D for t, p, *_ in D[f"{b}/{q}"]]
    x = np.array(sorted(x)); ud = np.ones(S)
    for h in range(48):
        m = (x[:, 0] >= h * 1800 - 900) & (x[:, 0] < h * 1800 + 2700)
        ud[h * 1800:(h + 1) * 1800] = np.median(x[m, 1]) if m.sum() > 10 else np.median(x[:, 1])
    return ud


def analyse():
    TD = (0, 10, 60, 300, 1800)
    sum_, tot = {}, {}
    dage = sorted(x[:-4] for x in os.listdir("revxdata") if x[0] == "2")
    for dag in dage:
        D, B = pickle.load(open(f"revxdata/{dag}.pkl", "rb")), pickle.load(open(f"revxdata/b{dag}.pkl", "rb"))
        ba = {q: basis(D, B, q) for q in ("USD", "EUR")}
        for s, x in D.items():
            if len(x) < 5:
                continue
            F = fair(D, B, s) * ba[s.split("/")[1]]
            k = x[:, 0].astype(int); ok = (k < S - 1900) & (k > 120) & np.isfinite(F[k - 100 if 0 else np.maximum(k - 100, 0)]); x, k = x[ok], k[ok]
            v = np.minimum(x[:, 1] * x[:, 2], 100)
            sg = x[:, 3]                                                         # 1: den, der handlede aktivt, købte (vi solgte)
            for j, dt in enumerate(TD):
                m = sg * (x[:, 1] / F[k + dt] - 1)
                m = np.clip(m, -.2, .2)
                sum_.setdefault(s, []).append((dag, dt, m.sum(), len(m), (m * v).sum(), v.sum()))
            for d in (.0002, .0005, .001, .0015, .002, .003, .005, .01):
                for L in (2, 15, 60):
                    ref = F[k - L]
                    q = np.where(sg > 0, ref * (1 + d), ref * (1 - d))
                    hit = np.where(sg > 0, x[:, 1] > q * 1.00001, x[:, 1] < q * .99999)
                    r = tot.setdefault((d, L), {}).setdefault(s, np.zeros(9))
                    for i, dt in enumerate((60, 300, 1800)):
                        m = np.clip(sg * (q / F[k + dt] - 1), -.2, .2)
                        r[i] += m[hit].sum(); r[3 + i] += (m * v)[hit].sum()
                    r[6] += hit.sum(); r[7] += v[hit].sum(); r[8] += 1
    print("\nHvad fik dem med faste bud pr. handel (i %), set 0/10/60/300/1800 sek. efter handlen. Kun beløb op til 100 pr. handel.")
    A = []
    for s, L in sum_.items():
        z = {dt: np.array([q[2:] for q in L if q[1] == dt]).sum(0) for dt in TD}
        A.append((z[0][1], s, [100 * z[dt][0] / max(z[dt][1], 1) for dt in TD], [100 * z[dt][2] / max(z[dt][3], 1e-9) for dt in TD]))
    for n, s, a, b in sorted(A, reverse=True):
        print("MARKOUT %-10s %6d handler | snit %s | efter beløb %s" % (s, n, " ".join("%+.3f" % q for q in a), " ".join("%+.3f" % q for q in b)))
    print("MARKOUT i alt", sum(q[0] for q in A), "| snit", " ".join("%+.3f" % (sum(q[0] * q[2][j] for q in A) / sum(q[0] for q in A)) for j in range(5)))
    print("\nVores egne bud d % fra Binances kurs, som var L sekunder gammel:", len(dage), "dage")
    for (d, L), R in tot.items():
        z = sum(R.values())
        print("BUD d %.2f%% L %2ds | %7.0f handler/dag | gevinst pr. handel efter 1/5/30 min %s | beløb/dag %8.0f | gevinst/dag %s" % (100 * d, L, z[6] / len(dage), " ".join("%+.3f%%" % (100 * q / max(z[6], 1)) for q in z[:3]), z[7] / len(dage), " ".join("%+.1f" % (q / len(dage)) for q in z[3:6])))
    d, L = .002, 15
    for s, z in sorted(tot[d, L].items(), key=lambda q: -q[1][4])[:50]:
        print("BUDPAR d 0,2%% L 15s %-10s %5.1f handler/dag | 1/5/30 min %s | gevinst/dag %s af beløb %.0f" % (s, z[6] / len(dage), " ".join("%+.3f%%" % (100 * q / max(z[6], 1)) for q in z[:3]), " ".join("%+.2f" % (q / len(dage)) for q in z[3:6]), z[7] / len(dage)))


if __name__ == "__main__":
    analyse() if "analyse" in sys.argv else main()
