"""Runde 46: står Krakens tynde futures skævt lige nu? Sammenligner hvert femte sekund Krakens bud med OKX' futures og Krakens eget indeks. MINUTTER styrer længden. Skriver kun antal, varighed og størrelse, ingen kurser."""
import json
import os
import time
import urllib.request
from collections import defaultdict

import numpy as np

UA = {"User-Agent": "Mozilla/5.0"}


def hent(u):
    with urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=15) as r: return json.load(r)


def main():
    t0 = time.time(); slut = t0 + 60 * float(os.environ.get("MINUTTER", 12)); L = defaultdict(list); n = fejl = 0; TAL = []
    while time.time() < slut:
        try:
            a = time.time(); k = hent("https://futures.kraken.com/derivatives/api/v3/tickers")["tickers"]; o = {x["instId"].split("-")[0]: (float(x["bidPx"]) + float(x["askPx"])) / 2 for x in hent("https://www.okx.com/api/v5/market/tickers?instType=SWAP")["data"] if x["instId"].endswith("-USDT-SWAP") and x["bidPx"] and x["askPx"]}; b = time.time()
        except Exception as e: fejl += 1; print("KN fejl", repr(e)[:100]); time.sleep(5); continue
        n += 1; T = [0] * 8
        for x in k:
            s = x["symbol"]
            if not s.startswith("PF_") or x.get("suspended") or not x.get("bid") or not x.get("ask"): continue
            m = s[3:-3]; ref = o.get(m); bid, ask, i = float(x["bid"]), float(x["ask"]), float(x.get("indexPrice") or 0)
            if ref and m not in ("LUNA2",):
                f = 10. ** round(np.log10(ask / ref)); ref *= f; d = max(ref / ask - 1, bid / ref - 1) * 100; side = 1 if bid / ref > ref / ask else -1
                if abs(ask / ref - 1) > .2: continue
                di = side * ((bid if side > 0 else ask) / i - 1) * 100 if i else np.nan; st = (float(x.get("bidSize") or 0) * bid) if side > 0 else (float(x.get("askSize") or 0) * ask)
                for j, g in enumerate((.3, .5, 1., 2.)): T[j] += d > g
                if d > .3: L[m].append((a, side, d, di, st, 100 * (ask / bid - 1), float(x.get("volumeQuote") or 0), float(x.get("fundingRate") or 0)))
        TAL.append(T[:4]); time.sleep(max(0, 5 - (time.time() - a)))
    A = np.array(TAL); print("KN", n, "billeder,", fejl, "fejl; futures der på et tilfældigt tidspunkt kan handles mindst 0,3 / 0,5 / 1 / 2 %% bedre end OKX: snit %s, højst %s" % (A.mean(0).round(2).tolist(), A.max(0).tolist()), flush=True)
    for m, v in sorted(L.items(), key=lambda q: -max(x[2] for x in q[1]))[:40]:
        v = np.array(v); print("KN %-9s i %3.0f%% af billederne mindst 0,3 %% skæv, >0,5: %3.0f%%, >1: %3.0f%% | snit %.2f%% højst %.2f%% (mod indeks %.2f) %s | bedste bud %.0f dollar, spread %.2f%%, omsat 24 t %.0f tusind dollar" % (m, 100 * len(v) / n, 100 * (v[:, 2] > .5).sum() / n, 100 * (v[:, 2] > 1).sum() / n, v[:, 2].mean(), v[:, 2].max(), np.nanmean(v[:, 3]), "for dyr" if v[:, 1].mean() > 0 else "for billig", np.median(v[:, 4]), np.median(v[:, 5]), v[-1, 6] / 1e3), flush=True)


if __name__ == "__main__":
    main()
