"""Runde 40: One Trading (hollandsk børs; Revolut X' futures handles her fra 9. dec. 2026). Via API koster faste bud -0,005 % og øjeblikkelige køb 0,015 %, og man kan gå både lang og kort med op til 10x.
Første kig: hvilke kontrakter findes, hvor stort er spreadet, hvor meget handles der, hvor langt går kursernes historik, og halter buddene efter Binance? Kun samlede tal."""
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter

import numpy as np

OT, BI = "https://api.onetrading.com/fast/v1", "https://data-api.binance.vision/api/v3"


def hent(u, **q):
    u = u + ("?" + urllib.parse.urlencode(q) if q else "")
    for k in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"}), timeout=20) as r: return json.load(r)
        except urllib.error.HTTPError as e:
            fejl = f"{e.code} {e.read()[:200]!r}"
            if e.code not in (429, 500, 502, 503): break
            time.sleep(2 + 3 * k)
        except Exception as e: fejl = repr(e)[:200]; time.sleep(2)
    raise RuntimeError(f"{u.split('?')[0]}: {fejl}")


def f(x):
    try: return float(x)
    except (TypeError, ValueError): return np.nan


def prov(navn, g):
    try: return g()
    except Exception as e: print("OX fejl", navn, str(e)[:300], flush=True)


if __name__ == "__main__":
    t0 = time.time(); I = prov("instruments", lambda: hent(OT + "/instruments")) or []; print("OX instrumenter", len(I), Counter((x.get("type"), x.get("state")) for x in I)); print("OX eksempel", json.dumps(I[-1])[:900] if I else "")
    A = {x["id"]: x for x in I if x.get("state") == "ACTIVE"}; print("OX aktive:", " ".join(f"{k}({x.get('type')})" for k, x in A.items())[:3000])
    T = prov("ticker", lambda: hent(OT + "/market-ticker")) or []; T = T if isinstance(T, list) else T.get("data", [T]); print("OX ticker", len(T), json.dumps(T[0])[:600] if T else "")
    B = {x["symbol"]: (f(x["bidPrice"]), f(x["askPrice"])) for x in hent(BI + "/ticker/bookTicker")}; eur, = [sum(B["EURUSDT"]) / 2]
    navn = lambda x: x.get("instrument_code") or x.get("id")
    for x in sorted(T, key=lambda x: -f(x.get("quote_volume") or 0)):
        n = navn(x)
        if n not in A: continue
        b, a = f(x.get("highest_bid")), f(x.get("lowest_ask")); bs = n.split("_")[0] + "USDT"; bm = sum(B[bs]) / 2 if bs in B else np.nan; q = n.split("_")[1] if "_" in n else ""; bm = bm / eur if q == "EUR" else bm
        O = prov("bog " + n, lambda: hent(f"{OT}/order-book/{n}")) or {}; m = (a + b) / 2; dyb = lambda side, s, d: sum(f(z.get("price")) * f(z.get("amount")) for z in O.get(side, []) if s * (f(z.get("price")) / m - 1) <= d)
        print("OX %-14s %-16s spread %.3f%% | handlet i døgnet %.0f %s | mod Binance %+.3f%% | i bogen inden for 0,05/0,2/1 %%: køb %s salg %s" % (n, A[n].get("type"), 100 * (a / b - 1), f(x.get("quote_volume")), q, 100 * (m / bm - 1), "/".join("%.0f" % dyb("bids", -1, d) for d in (.0005, .002, .01)), "/".join("%.0f" % dyb("asks", 1, d) for d in (.0005, .002, .01))), flush=True); time.sleep(.2)
    print("OX sek.", round(time.time() - t0), flush=True)
    for n in [x for x in ("BTC_USD_P", "BTC_USD_F", "BTC_EUR", "ETH_EUR", "SOL_EUR") if x in A] + [k for k, x in A.items() if "FUTURE" in str(x.get("type"))][:4]:
        for fra, til in (("2026-12-21T00:00:00Z", "2026-12-22T00:00:00Z"), ("2026-06-01T00:00:00Z", "2026-06-02T00:00:00Z"), ("2025-06-01T00:00:00Z", "2025-06-02T00:00:00Z"), ("2024-06-03T00:00:00Z", "2024-06-04T00:00:00Z")):
            c = prov("lys " + n, lambda: hent(f"{OT}/candlesticks/{n}", unit="MINUTES", period=1, **{"from": fra, "to": til})); svar = str(c)[:200]; c = c.get("candlesticks") if isinstance(c, dict) else c; c = [z for z in c or [] if isinstance(z, dict) and fra <= z["start_time"] < til]
            if not c: print("OX lys", n, fra[:10], "ingen:", svar)
            else: v = [f(z.get("volume")) for z in c]; print("OX lys", n, fra[:10], len(c), "minutter, med handel:", sum(q > 0 for q in v), "| eksempel", json.dumps(c[0])[:400] if c and fra[:4] == "2026" else "", flush=True)
            time.sleep(.3)
    prov("gebyrer", lambda: print("OX gebyrer", json.dumps(hent(OT + "/fees"))[:1200])); prov("rente", lambda: print("OX rente", json.dumps(hent(OT + "/funding-rate"))[:800]))
    # et minut: halter buddene efter Binance?
    P = [n for n in map(navn, T) if n in A and n.split("_")[0] + "USDT" in B]; S = []; slut = time.time() + 60 * float(os.environ.get("MIN", "3"))
    while time.time() < slut:
        a0 = time.time()
        try: x = {navn(z): (f(z.get("highest_bid")), f(z.get("lowest_ask"))) for z in hent(OT + "/market-ticker")}; y = {z["symbol"]: (f(z["bidPrice"]), f(z["askPrice"])) for z in hent(BI + "/ticker/bookTicker", symbols=json.dumps(sorted({n.split("_")[0] + "USDT" for n in P} | {"EURUSDT"}), separators=(",", ":")))}
        except Exception as e: print("OX fejl", str(e)[:200]); time.sleep(2); continue
        e = sum(y["EURUSDT"]) / 2; S.append([(*x.get(n, (np.nan, np.nan)), *(z / (e if n.split("_")[1] == "EUR" else 1) for z in y[n.split("_")[0] + "USDT"])) for n in P]); time.sleep(max(0, a0 + 1 - time.time()))
    S = np.array(S); m = (S[:, :, 0] + S[:, :, 1]) / 2; bm = (S[:, :, 2] + S[:, :, 3]) / 2; r = m / bm; sk = np.nanmedian(r, 0)
    for i, n in enumerate(P): F = bm[:, i] * sk[i]; u, k = F / S[:, i, 1] - 1, S[:, i, 0] / F - 1; print("OX halt %-14s billeder %d, ændret i %d | salgsbud under Binance (med normal skævhed) højst %+.3f%%, købsbud over højst %+.3f%% | over 0,03 %%: %d gange" % (n, len(S), (np.diff(S[:, i, 0]) != 0).sum(), 100 * np.nanmax(u), 100 * np.nanmax(k), ((u > .0003) | (k > .0003)).sum()), flush=True)
    print("OX færdig", round(time.time() - t0))
