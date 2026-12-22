"""Runde 32, pilot 2: glemte bud på amerikanske aktier som tokens på Kraken (0 % på faste bud, 0,08 % for at tage et). Kurserne fra den rigtige børs er Alpacas minutkurser (SIP), også før og efter åbningstid.
Et salgsbud er glemt, hvis nogen køber det til en pris, der er mindst x under den LAVESTE kurs på den rigtige aktie i både det minut og minuttet før. Omvendt for købsbud. Kun samlede tal."""
import json
import os
import time
import urllib.parse
import urllib.request
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone

import numpy as np

API = "https://api.kraken.com/0/public/"; UD = "revxdata"; DAGE = os.environ.get("DAGE", "2026-12-15,2026-12-16,2026-12-17,2026-12-18,2026-12-21").split(",")


def hent(url, hoved=None, forsoeg=6):
    for n in range(forsoeg):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "python"} | (hoved or {})), timeout=60) as r: return json.load(r)
        except Exception as e:
            if n == forsoeg - 1: print("K2 opgav", url.split("?")[0], repr(e)[:120]); return None
            time.sleep(3 * (n + 1))


def kraken(navn, **q):
    for n in range(6):
        d = hent(API + navn + "?" + urllib.parse.urlencode(q))
        if d is None: return None
        if not d.get("error"): return d["result"]
        time.sleep(4 * (n + 1))
    print("K2 fejl", navn, q, d["error"]); return None


def handler(par, fra, til):
    """[tid, pris, antal, side (1: nogen købte)]"""
    ud, siden = [], int(fra * 1e9)
    for _ in range(80):
        r = kraken("Trades", pair=par, count=1000, since=siden, asset_class="tokenized_asset"); time.sleep(1.05)
        if not r: break
        L = next(v for k, v in r.items() if k != "last"); ud += [(float(x[2]), float(x[0]), float(x[1]), 1. if x[3] == "b" else -1.) for x in L if x[2] < til]; ny = int(r["last"])
        if len(L) < 1000 or ny <= siden or (L and L[-1][2] >= til): break
        siden = ny
    return np.array(sorted(set(ud))) if ud else np.zeros((0, 4))


def barer(symboler, fra, til):
    H = {"APCA-API-KEY-ID": os.environ["ALPACA_KEY_ID"], "APCA-API-SECRET-KEY": os.environ["ALPACA_SECRET_KEY"]}; ud = defaultdict(list)
    for i in range(0, len(symboler), 50):
        side = None
        while True:
            q = dict(symbols=",".join(symboler[i:i + 50]), timeframe="1Min", start=fra, end=til, limit=10000, adjustment="raw", feed="sip") | ({"page_token": side} if side else {})
            d = hent("https://data.alpaca.markets/v2/stocks/bars?" + urllib.parse.urlencode(q), H)
            if not d: break
            for s, L in d["bars"].items(): ud[s] += [(datetime.fromisoformat(x["t"].replace("Z", "+00:00")).timestamp(), x["o"], x["h"], x["l"], x["c"], x["v"]) for x in L]
            side = d.get("next_page_token")
            if not side: break
    return {s: np.array(v) for s, v in ud.items()}


def main():
    t0 = time.time(); T = kraken("AssetPairs", aclass_base="tokenized_asset"); par = {k: v["base"][:-1] for k, v in T.items() if v["base"].endswith("x") and v["status"] == "online"}; fra, til = (datetime.fromisoformat(d).replace(tzinfo=timezone.utc).timestamp() for d in (DAGE[0], str(date.fromisoformat(DAGE[-1]) + timedelta(days=1))))
    vol = {}
    for i in range(0, len(par), 40):
        for k, x in (kraken("Ticker", pair=",".join([*par][i:i + 40]), asset_class="tokenized_asset") or {}).items(): vol[k] = float(x["v"][1]) * float(x["p"][1])
        time.sleep(1.1)
    print("K2", len(par), "aktier | sek.", round(time.time() - t0), flush=True); H = {}
    for k in sorted(par, key=lambda k: -vol.get(k, 0)):
        x = handler(k, fra, til)
        if len(x): H[k] = x
    print("K2 hentet", len(H), "aktier med", sum(map(len, H.values())), "handler | sek.", round(time.time() - t0), flush=True); B = barer(sorted({par[k] for k in H}), f"{DAGE[0]}T00:00:00Z", f"{DAGE[-1]}T23:59:00Z"); print("K2 rigtige kurser for", len(B), "af", len(H), "| mangler:", " ".join(sorted(par[k] for k in H if par[k] not in B))[:400], "| sek.", round(time.time() - t0), flush=True)
    import pickle; os.makedirs(UD, exist_ok=True); pickle.dump((par, H, B), open(f"{UD}/kraken.pkl", "wb"))
    n0 = int(fra // 60); N = int((til - fra) // 60); R = []
    for k, x in H.items():
        b = B.get(par[k])
        if b is None: continue
        lav, hoej, luk = np.full(N, np.nan), np.full(N, np.nan), np.full(N, np.nan); i = (b[:, 0] // 60).astype(int) - n0; m = (i >= 0) & (i < N); lav[i[m]], hoej[i[m]], luk[i[m]] = b[m, 3], b[m, 2], b[m, 4]
        j = (x[:, 0] // 60).astype(int) - n0; j = np.clip(j, 1, N - 1); L, Hh = np.fmin(lav[j], lav[j - 1]), np.fmax(hoej[j], hoej[j - 1]); ok = np.isfinite(lav[j]) & np.isfinite(lav[j - 1]); et = (x[:, 0] / 3600 - 5) % 24                                 # New York-tid (vinter)
        for z in np.flatnonzero(ok): R.append((k, x[z, 0], x[z, 1], x[z, 2] * x[z, 1], x[z, 3], L[z] / x[z, 1] - 1, x[z, 1] / Hh[z] - 1, et[z], luk[min(j[z] + 5, N - 1)] / x[z, 1] - 1, luk[min(j[z] + 15, N - 1)] / x[z, 1] - 1))
    print("K2 handler med rigtig kurs i samme minut:", len(R), "af", sum(map(len, H.values()))); a = np.array([r[1:] for r in R]); navn = np.array([r[0] for r in R]); aaben = (a[:, 6] >= 9.5) & (a[:, 6] < 16)
    for tekst, m0 in (("åbningstid", aaben), ("før og efter", ~aaben)):
        for s, side, kol in (("glemte salgsbud", 1, 4), ("glemte købsbud", -1, 5)):
            for x in (.001, .002, .003, .004, .006, .01, .02):
                m = m0 & (a[:, 3] == side) & (a[:, kol] > x)
                if m.any(): e = a[m]; w = np.minimum(e[:, 2], 36); print("K2 %-12s %s mindst %.1f%% skævt: %d handler, %.1f om dagen, %.0f USD om dagen, i %d aktier, median %.0f USD | skævhed i snit %.2f%% | fordel ved højst 36 USD pr. handel: %.2f USD om dagen efter 0,08%% | rigtig kurs 5 min efter %+.2f%%, 15 min %+.2f%% | mest: %s" % (
                    tekst, s, 100 * x, m.sum(), m.sum() / len(DAGE), e[:, 2].sum() / len(DAGE), len(set(navn[m])), np.median(e[:, 2]), 100 * e[:, kol].mean(), (w * (e[:, kol] - .0008)).sum() / len(DAGE), 100 * side * np.nanmean(e[:, 7]), 100 * side * np.nanmean(e[:, 8]), " ".join(f"{q[:-4]}:{c}" for q, c in zip(*[z[np.argsort(-np.unique(navn[m], return_counts=True)[1])][:8] for z in np.unique(navn[m], return_counts=True)]))), flush=True)
    print("K2 færdig | sek.", round(time.time() - t0))


if __name__ == "__main__":
    main()
