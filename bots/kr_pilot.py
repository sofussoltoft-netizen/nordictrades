"""Runde 32, pilot: amerikanske aktier som tokens ("xStocks") på Kraken Pro. Faste bud er gratis (0 %), at tage et bud koster 0,08 %. Hvilke par findes, hvor store er spreads, og hvor meget handles der? Kun samlede tal."""
import json
import sys
import time
import urllib.parse
import urllib.request

API = "https://api.kraken.com/0/public/"


def kald(navn, **q):
    for n in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(API + navn + ("?" + urllib.parse.urlencode(q) if q else ""), headers={"User-Agent": "python"}), timeout=30) as r: d = json.load(r)
            if d.get("error"): print("KP fejl", navn, q, d["error"]); time.sleep(3 * (n + 1)); continue
            return d["result"]
        except Exception as e: print("KP forsøg", n, navn, q, repr(e)[:120]); time.sleep(3 * (n + 1))
    return None


A = kald("AssetPairs"); print("KP par i alt", len(A)); T = kald("AssetPairs", aclass_base="tokenized_asset"); print("KP tokeniserede", len(T) if T else T)
print("KP eksempel", json.dumps(next(iter((T or A).items())))[:900])
nul = {k: v for k, v in A.items() if v.get("fees_maker") and v["fees_maker"][0][1] == 0}; print("KP par med 0 %% på faste bud blandt de almindelige: %d:" % len(nul), " ".join("%s(%s)" % (v.get("wsname", k), v["fees"][0][1]) for k, v in nul.items())[:3000])
from collections import Counter
print("KP gebyrtrin, almindelige par (taker, maker): ", Counter((v["fees"][0][1], v["fees_maker"][0][1]) for v in A.values() if v.get("fees") and v.get("fees_maker")).most_common(12))
if T:
    print("KP gebyrtrin, tokeniserede: ", Counter((v["fees"][0][1], v["fees_maker"][0][1]) for v in T.values() if v.get("fees") and v.get("fees_maker")).most_common(12), "| valutaer", Counter(v["quote"] for v in T.values()), "| status", Counter(v.get("status") for v in T.values()))
    L = []; navne = list(T)
    for i in range(0, len(navne), 40):
        r = kald("Ticker", pair=",".join(navne[i:i + 40]), asset_class="tokenized_asset") or {}
        for k, x in r.items():
            a, b, sidst, vol, vw, n = float(x["a"][0]), float(x["b"][0]), float(x["c"][0]), float(x["v"][1]), float(x["p"][1]), x["t"][1]
            L.append((vol * vw, k, n, 200 * (a - b) / (a + b) if a and b else None, float(x["a"][2]) * a, float(x["b"][2]) * b))
        time.sleep(1.2)
    L.sort(reverse=True); print("KP handlet i alt seneste døgn: %.0f USD i %d par, %d handler" % (sum(x[0] for x in L), len(L), sum(x[2] for x in L)))
    for v, k, n, s, qa, qb in L[:60]: print("KP %-14s %10.0f USD/døgn %6d handler, spread %s%%, bedste salgsbud %.0f USD, købsbud %.0f USD" % (k, v, n, "%.3f" % s if s is not None else "-", qa, qb))
    print("KP par med mere end 1.000 USD/døgn:", sum(x[0] > 1000 for x in L), "| mere end 10.000:", sum(x[0] > 1e4 for x in L), "| mere end 100.000:", sum(x[0] > 1e5 for x in L))
    k = L[0][1]; r = kald("Trades", pair=k, count=1000, asset_class="tokenized_asset"); r = r and next(v for a, v in r.items() if a != "last"); print("KP handler", k, len(r), "fra", time.strftime("%d/%m %H:%M", time.gmtime(float(r[0][2]))), "til", time.strftime("%d/%m %H:%M", time.gmtime(float(r[-1][2]))), "felter", len(r[0]), [type(x).__name__ for x in r[0]])
    r = kald("Trades", pair=k, count=1000, since=int((time.time() - 86400 * 200) * 1e9), asset_class="tokenized_asset"); r = r and next(v for a, v in r.items() if a != "last"); print("KP historik 200 dage tilbage:", len(r) if r else r, time.strftime("%d/%m-%y %H:%M", time.gmtime(float(r[0][2]))) if r else "")
