"""Runde 41: hele dage fra Bitvavo eller Kraken i samme format som Revolut X-søgningen, så de samme regnestykker kan bruges. BOERS=bitvavo|kraken, DAGE=2026-01-03,2026-…
Par: de 56 mest handlede de foregående 30 dage + alle andre, når mønten har svinget mindst 15 % på 24 timer på Binance. USDC-par skrives som USD. Mønter, der siden er taget af børsen, mangler. Gemmes kun i Actions' interne cache."""
import os
import pickle
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import numpy as np
from . import revolutx as rx
from .dybe_andre import STORE, hent
from .revx_vild_hent import udsving

BOERS, MAPPE, MINDST, ANTAL = os.environ.get("BOERS", "bitvavo"), "revxdata", .15, int(os.environ.get("ANTAL", 56)); _sidst = [0.]


def ro(s):
    time.sleep(max(0, _sidst[0] + s - time.time())); _sidst[0] = time.time()


class Bitvavo:
    U = "https://api.bitvavo.com/v2"

    def par(self): return {f"{x['base']}/{'EUR' if x['quote'] == 'EUR' else 'USD'}": x["market"] for x in hent(self.U + "/markets") if x["status"] == "trading" and x["quote"] in ("EUR", "USDC") and x["base"] not in STORE}

    def dagligt(self, k):
        """{dato: omsætning i parrets valuta}"""
        ro(.08); return {time.strftime("%Y-%m-%d", time.gmtime(a[0] / 1000)): float(a[4]) * float(a[5]) for a in hent(f"{self.U}/{k}/candles", interval="1d", limit=1440)}

    def handler(self, k, dag):
        fra, til, ud = rx.ms(dag), rx.ms(dag) + 86399_999, {}
        for _ in range(400):
            ro(.32); x = hent(f"{self.U}/{k}/trades", limit=1000, start=fra, end=til); n = len(ud)
            for a in x: ud[a["id"]] = ((a["timestamp"] - fra) / 1000, float(a["price"]), float(a["amount"]), 1 if a["side"] == "buy" else -1)
            if len(x) < 1000 or len(ud) == n: break
            til = min(a["timestamp"] for a in x)
        return np.array(sorted(ud.values())) if ud else np.zeros((0, 4))


class Kraken:
    U = "https://api.kraken.com/0/public"

    def par(self):
        om = {"XBT": "BTC", "XDG": "DOGE"}; ud = {}
        for k, v in hent(self.U + "/AssetPairs")["result"].items():
            if v.get("wsname") and v.get("status", "online") == "online":
                b, q = v["wsname"].split("/"); b = om.get(b, b)
                if q in ("USD", "EUR") and b not in STORE: ud[f"{b}/{q}"] = k
        return ud

    def dagligt(self, k):
        ro(1.); r = hent(self.U + "/OHLC", pair=k, interval=1440)["result"]; return {time.strftime("%Y-%m-%d", time.gmtime(a[0])): float(a[5]) * float(a[6]) for a in next(v for n, v in r.items() if n != "last")}

    def handler(self, k, dag):
        fra, ud = rx.ms(dag) / 1000, []; s = str(int(fra) * 10**9)
        for _ in range(100):
            ro(1.); r = hent(self.U + "/Trades", pair=k, since=s, count=1000).get("result", {}); x = next((v for n, v in r.items() if n != "last"), []); ud += [(float(a[2]) - fra, float(a[0]), float(a[1]), 1 if a[3] == "b" else -1) for a in x]
            if len(x) < 1000 or float(x[-1][2]) >= fra + 86400: break
            s = r["last"]
        return np.array(sorted(a for a in ud if 0 <= a[0] < 86400)) if ud else np.zeros((0, 4))


def trin(x):
    """5 betydende cifre, som Bitvavo bruger; tæt nok på for Kraken."""
    return 10. ** (np.floor(np.log10(np.median(x[:, 1]))) - 4)


def main():
    t0 = time.time(); os.makedirs(MAPPE, exist_ok=True); B_ = {"bitvavo": Bitvavo, "kraken": Kraken}[BOERS](); dage = os.environ["DAGE"].split(","); P = B_.par(); paa = {m for m in {p.split("/")[0] for p in P} if rx.findes(m, dage[-1]) or rx.findes(m, dage[0])}; P = {p: k for p, k in P.items() if p.split("/")[0] in paa}; O = {}
    for p, k in P.items():
        try: O[p] = B_.dagligt(k)
        except Exception as e: print("BH fejl", k, repr(e)[:120], flush=True); O[p] = {}
    print("BH", BOERS, len(P), "par på Binance,", len(paa), "mønter | sek.", round(time.time() - t0), flush=True)
    for dag in dage:
        d0 = date.fromisoformat(dag); snit = {p: sum(o.get(str(d0 - timedelta(days=i)), 0.) for i in range(1, 31)) / 30 * (1.1 if p.endswith("EUR") else 1) for p, o in O.items()}; findes = [p for p in P if O[p].get(dag)]; top = sorted((p for p in findes if snit[p] > 0), key=lambda p: -snit[p])[:ANTAL]
        moenter = sorted({p.split("/")[0] for p in findes})
        with ThreadPoolExecutor(12) as ex: V = {m: v for m, v in zip(moenter, ex.map(lambda m: udsving(m, dag), moenter)) if v is not None}
        mx = {m: float(np.nanmax(v[179:1380])) for m, v in V.items()}; vilde = [p for p in findes if p not in top and mx.get(p.split("/")[0], 0) >= MINDST]; t1 = time.time()
        H, H2 = ({p: x for p in L for x in [B_.handler(P[p], dag)] if len(x) >= 20} for L in (top, vilde)); t2 = time.time(); m1 = [*dict.fromkeys(p.split("/")[0] for p in H), "EUR"]; m2 = sorted({p.split("/")[0] for p in H2} - {*m1})
        with ThreadPoolExecutor(3) as ex: R = {m: b for m, b in zip(m1 + m2, ex.map(lambda m: rx.binance(m, dag) if rx.findes(m, dag) else None, m1 + m2)) if b is not None}
        B, B2 = ({m: R[m] for m in L if m in R} for L in (m1, m2)); par = {p: trin(x) for p, x in {**H2, **H}.items()}
        if "EUR" not in B: print("BH", dag, "ingen eurokurs", flush=True); continue
        pickle.dump(H, open(f"{MAPPE}/{dag}.pkl", "wb")); pickle.dump(B, open(f"{MAPPE}/m{dag}.pkl", "wb")); pickle.dump((H2, V, B2, par), open(f"{MAPPE}/v{dag}.pkl", "wb"))
        print("BH", dag, "| top", len(H), "par", sum(map(len, H.values())), "handler | vilde", len(H2), "par", sum(map(len, H2.values())), "handler | mindste i top %.0f USD/dag" % snit[top[-1]], "| handler %.0f sek., kurser %.0f sek. | i alt %.0f sek., %.0f MB" % (t2 - t1, time.time() - t2, time.time() - t0, sum(os.path.getsize(f"{MAPPE}/{x}") for x in os.listdir(MAPPE)) / 1e6), flush=True)


if __name__ == "__main__":
    main()
