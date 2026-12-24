"""Runde 13, del 1: Revolut X har 0 % i gebyr for faste bud. Tjener dem, der stiller faste bud, penge? Her måles spread, antal handler og hvor langt handelshistorikken går tilbage.
Åbne data uden nøgle, højst ét kald i sekundet."""
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter

BASE = "https://revx.revolut.com/api"
_n = [0.]


def get(sti, **q):
    url = BASE + sti + ("?" + urllib.parse.urlencode(q) if q else "")
    for forsoeg in range(8):
        time.sleep(max(0, _n[0] - time.time()))
        _n[0] = time.time() + 1.02
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"}), timeout=30) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 429 or e.code >= 500:
                time.sleep(min(30, float(e.headers.get("Retry-After", 2000)) / 1000) + forsoeg)
                continue
            raise RuntimeError(f"{e.code} {sti} {e.read()[:300]}")
    raise RuntimeError("opgav " + sti)


def main():
    p = get("/1.0/public/configuration/pairs", region="EEA")
    P = p.get("data", p)
    print("PAR", len(P), "eksempel", json.dumps(P[0] if isinstance(P, list) else dict(list(P.items())[:1]))[:500])
    t = get("/1.0/public/tickers", region="EEA")
    T = t.get("data", t)
    print("TICKER", len(T), "eksempel", json.dumps(T[0])[:500])
    f = lambda x, k: float(x.get(k) or 0)
    L = []
    for x in T:
        b, a = f(x, "bid"), f(x, "ask")
        if b > 0 and a > 0:
            L.append((next((f(x, k) for k in ("quote_volume_24h", "volume_24h", "quote_volume", "volume") if k in x), 0), x.get("symbol"), 100 * (a - b) / (a + b) * 2))
    for v, s, sp in sorted(L, key=lambda q: str(q[1]))[:400]:
        print("SPREAD", s, "%.3f%%" % sp, "omsætning", round(v, 2))
    nu = int(time.time() * 1000)
    for dage in (0, 1, 7, 30, 90, 180, 365):
        slut = nu - dage * 86400_000 - 3600_000
        try:
            r = get("/1.0/public/trades/all", region="EEA", start_date=slut - 600_000, end_date=slut, limit=100)
            d = r.get("data", [])
            print("HANDLER for", dage, "dage siden, 10 minutter:", len(d), "flere" if (r.get("metadata") or {}).get("next_cursor") else "", json.dumps(d[0])[:400] if d and dage == 0 else "")
        except RuntimeError as e:
            print("HANDLER for", dage, "dage siden:", e)
    c, n, q = Counter(), 0, dict(region="EEA", start_date=nu - 7200_000, end_date=nu - 3600_000, limit=100)
    while n < 240:
        r = get("/1.0/public/trades/all", **q); n += 1
        for x in r.get("data", []):
            c[x.get("symbol") or x.get("s") or x.get("aid")] += 1
        cur = (r.get("metadata") or {}).get("next_cursor")
        if not cur:
            break
        q["cursor"] = cur
    print("EN TIME:", sum(c.values()), "handler,", n, "kald,", c.most_common(60))


if __name__ == "__main__":
    main()
