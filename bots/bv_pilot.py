"""Runde 41, første kig: Bitvavo (danskere kan bruge den; EUR-par 0,15/0,25 %, USDC-par 0,05/0,05 % i gebyr). Hvor mange par, hvor stort spread, og kan gamle handler hentes? Kun samlede tal."""
import json
import time
from collections import Counter, defaultdict

import numpy as np
from .dybe_andre import hent

U = "https://api.bitvavo.com/v2"
if __name__ == "__main__":
    M = [x for x in hent(U + "/markets") if x["status"] == "trading"]; print("BV par", len(M), Counter(x["quote"] for x in M)); print("BV eksempel", json.dumps(M[0])[:700])
    B = {x["symbol"]: (float(x["bidPrice"]), float(x["askPrice"])) for x in hent("https://data-api.binance.vision/api/v3/ticker/bookTicker") if float(x["bidPrice"]) > 0}; eur = sum(B["EURUSDT"]) / 2
    T = {x["market"]: x for x in hent(U + "/ticker/24h")}; K = {x["market"]: x for x in hent(U + "/ticker/book")}; R = defaultdict(list)
    for x in M:
        k, b, q = x["market"], x["base"], x["quote"]; t, o = T.get(k, {}), K.get(k, {})
        try: sp = float(o["ask"]) / float(o["bid"]) - 1; vol = float(t.get("volumeQuote") or 0) * (eur if q == "EUR" else 1)
        except (KeyError, TypeError, ValueError): continue
        R[q].append((vol, sp, k, b + "USDT" in B))
    for q, r in R.items():
        r.sort(reverse=True); print("BV", q, len(r), "par, omsat i døgnet %.1f mio. USD, på Binance %d | spread median %.2f%%, for de 50 største %.2f%% | størst: %s" % (sum(a[0] for a in r) / 1e6, sum(a[3] for a in r), 100 * np.median([a[1] for a in r]), 100 * np.median([a[1] for a in r[:50]]), " ".join("%s %.2fm" % (a[2], a[0] / 1e6) for a in r[:12])), "| nr. 50/100/200: %s" % " ".join("%.0f" % r[i][0] for i in (49, 99, 199) if i < len(r)), flush=True)
    for k in ("GTC-EUR", "SOL-EUR", "SOL-USDC", "GTC-USDC", "ADA-EUR"):
        for d in ("2026-12-10", "2026-09-10", "2026-03-10", "2025-06-10"):
            a = int(time.mktime(time.strptime(d + " UTC", "%Y-%m-%d %Z"))) * 1000
            try: x = hent(f"{U}/{k}/trades", .3, limit=1000, start=a, end=a + 86399999); print("BV", k, d, len(x), "handler", json.dumps(x[0])[:160] if x else "", flush=True)
            except Exception as e: print("BV", k, d, "fejl", repr(e)[:150], flush=True)
