"""Runde 42: når Binance melder, at en mønt fjernes, falder den i timevis. Kan en dansker sælge den kort? Tjekker Krakens futures (historik pr. minut) og OKX' europæiske futures (kun dagens liste).
fjern_liste.txt: tidspunkt for Binances offentlige melding og mønt. Kun samlede tal og afkast skrives ud."""
import json
import os
import time
import urllib.error
import urllib.request
from collections import defaultdict

import numpy as np

UA = {"User-Agent": "Mozilla/5.0", "Accept": "application/json"}


def hent(u):
    for k in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=30) as r: return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 520) and k < 3: time.sleep(5 + 10 * k); continue
            return {"fejl": e.code, "tekst": e.read()[:120]}
        except OSError: time.sleep(3)
    return {"fejl": "net"}


def main():
    E = [(int(a), b) for a, b in (l.split() for l in open(os.path.join(os.path.dirname(__file__), "fjern_liste.txt")))]
    I = hent("https://futures.kraken.com/derivatives/api/v3/instruments")["instruments"]; nu = {i["symbol"][3:-3] for i in I if i["symbol"].startswith("PF_") and i["symbol"].endswith("USD")}; print("FB Kraken har nu", len(nu), "evighedsfutures", flush=True)
    X = hent("https://www.okx.com/api/v5/public/instruments?instType=FUTURES").get("data", []); X = {x["instId"].split("-")[0] for x in X if x.get("instCategory") in ("1", None, "") and int(x.get("expTime") or 0) / 1000 - time.time() > 400 * 86400}; print("FB OKX' europæiske futures nu:", len(X), "mønter |", " ".join(sorted(X)), flush=True)
    print("FB Kraken nu:", " ".join(sorted(nu)), flush=True); print("FB fjernede mønter, der stadig findes på Kraken-futures:", " ".join(sorted({m for _, m in E} & nu)), "| på OKX:", " ".join(sorted({m for _, m in E} & X)), flush=True)
    R = defaultdict(list)
    for t, m in E:
        if t < 1672531200: continue
        d = hent(f"https://futures.kraken.com/api/charts/v1/trade/PF_{m}USD/1m?from={t - 3600}&to={t + 14400 + 1200}"); c = d.get("candles") or []; time.sleep(.25)
        if not c: R["intet", time.gmtime(t).tm_year].append(m); continue
        a = np.array([[x["time"] / 1000, *(float(x[k]) for k in ("open", "high", "low", "close", "volume"))] for x in c]); a = a[a[:, 5] > 0]
        if len(a) < 3: R["tom", time.gmtime(t).tm_year].append(m); continue
        p = lambda q: (a[a[:, 0] <= q - 60][-1:, 4] if (a[:, 0] <= q - 60).any() else a[:1, 1])[0]; n = lambda q: (a[a[:, 0] >= q][:1, 1] if (a[:, 0] >= q).any() else a[-1:, 4])[0]      # sidste handel før q; første handel efter q
        f = p(t); R["ok", time.gmtime(t).tm_year].append((t, m, *(100 * (1 - p(t + d1 + h) / n(t + d1)) for d1 in (60, 300, 900) for h in (3600, 14400)))); e = (a[:, 0] >= t) & (a[:, 0] < t + 3600)
        print("FB", time.strftime("%F %H:%M", time.gmtime(t)), m, "fald før ind 60/300/900 s: %s | kort fra 60 s 1t/4t %+.1f/%+.1f, 300 s %+.1f/%+.1f, 900 s %+.1f/%+.1f" % (" ".join("%+.1f" % (100 * (n(t + d1) / f - 1)) for d1 in (60, 300, 900)), *R["ok", time.gmtime(t).tm_year][-1][2:]), "| minutter med handel 1. time %d, handlet %.0f tusind USD" % (e.sum(), (a[e, 5] * a[e, 4]).sum() / 1e3), flush=True)
    for k, v in sorted(R.items(), key=lambda z: (z[0][1], z[0][0])):
        if k[0] == "ok": x = np.array([y[2:] for y in v]); print("FB samlet", *k, len(v), "mønter, snit", " ".join("%+.1f" % z for z in x.mean(0)), "| median", " ".join("%+.1f" % z for z in np.median(x, 0)), "| i plus", " ".join("%.0f%%" % z for z in 100 * (x > 0).mean(0)))
        else: print("FB samlet", *k, len(v), "mønter:", " ".join(v))


if __name__ == "__main__":
    main()
