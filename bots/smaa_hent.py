"""Henter kurser og nyheder for amerikanske aktier, der åbner med et stort kursspring. Også aktier, der siden er afnoteret."""
import os
import pickle
import re
import threading
import time
import urllib.parse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone

import numpy as np
from .data import NY, alpaca_headers, get

DIR = "smaadata"
FROM, TO = date(2021, 1, 1), date(2026, 12, 18)
SKIP = re.compile(r"\b(ETF|ETN|Fund|Funds|ProShares|Direxion|iShares|SPDR|Warrants?|Units?|Rights?|Preferred|Notes?|Debentures?|Depositary Shares, each|T-Rex|GraniteShares|Tradr|Defiance|Leverage Shares|YieldMax|2X|3X)\b", re.I)
hd = alpaca_headers()
_lock, _next = threading.Lock(), [0.0]


def api(url):
    with _lock:   # højst ca. 185 kald i minuttet
        t = max(time.time(), _next[0])
        _next[0] = t + 60 / 185
    time.sleep(max(0, t - time.time()))
    return get(url, hd)


def pages(base, q, key):
    while True:
        d = api(base + "?" + urllib.parse.urlencode(q))
        yield d.get(key) or {}
        if not d.get("next_page_token"):
            return
        q["page_token"] = d["next_page_token"]


def saved(name, make):
    p = f"{DIR}/{name}.pkl"
    if not os.path.exists(p):
        t = time.time()
        x = make()
        with open(p + ".tmp", "wb") as f:
            pickle.dump(x, f, protocol=4)
        os.replace(p + ".tmp", p)
        print(name, "hentet på", round(time.time() - t), "sek", flush=True)
    return pickle.load(open(p, "rb"))


def assets():
    out = {}
    for st in ("inactive", "active"):
        for a in api(f"https://paper-api.alpaca.markets/v2/assets?asset_class=us_equity&status={st}"):
            if re.fullmatch(r"[A-Z]{1,5}", a["symbol"]) and not SKIP.search(a["name"] or ""):
                out[a["symbol"]] = (a["name"], st, a["exchange"])
    return out


def daily(syms, adj):
    def one(ss):
        r = defaultdict(list)
        q = dict(symbols=",".join(ss), timeframe="1Day", start=str(FROM - timedelta(days=45)), end=str(TO), limit=10000,
                 adjustment=adj, feed="sip")
        for bars in pages("https://data.alpaca.markets/v2/stocks/bars", q, "bars"):
            for s, rows in bars.items():
                r[s] += [(date.fromisoformat(b["t"][:10]).toordinal(), b["o"], b["h"], b["l"], b["c"], b["v"]) for b in rows]
        return {s: np.array(v) for s, v in r.items()}
    out = {}
    with ThreadPoolExecutor(10) as ex:
        for r in ex.map(one, [syms[i:i + 100] for i in range(0, len(syms), 100)]):
            out.update(r)
    return out


def events(raw, adj):
    """Kun ting, man kender ved åbning: kursspring, pris og de foregående dages omsætning."""
    ev = defaultdict(list)
    for s, a in adj.items():
        r = raw.get(s)
        if r is None or len(r) != len(a) or len(a) < 12:
            continue
        for i in range(10, len(a)):
            if a[i, 0] < FROM.toordinal() or a[i, 0] - a[i - 1, 0] > 6:
                continue
            gap, px = a[i, 1] / a[i - 1, 4] - 1, r[i, 1]
            dv = float(np.median(r[max(0, i - 20):i, 4] * r[max(0, i - 20):i, 5]))
            if abs(gap) >= .08 and 1 <= px <= 50 and dv >= 2e5:
                ev[int(a[i, 0])].append((s, float(gap), float(px), dv, float(r[i - 1, 4]), float(a[i - 1, 4] / a[max(0, i - 6), 4] - 1)))
    return dict(ev)


def intraday(ev):
    def one(x):
        d, L = x
        D = date.fromordinal(d)
        t0 = int(datetime(D.year, D.month, D.day, 4, tzinfo=NY).timestamp())
        out = {}
        syms = sorted(L, key=lambda e: -e[3])[:120]
        for i in range(0, len(syms), 60):
            q = dict(symbols=",".join(e[0] for e in syms[i:i + 60]), timeframe="5Min", limit=10000, adjustment="raw", feed="sip",
                     start=datetime.fromtimestamp(t0, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                     end=datetime.fromtimestamp(t0 + 12 * 3600 - 1, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
            for bars in pages("https://data.alpaca.markets/v2/stocks/bars", q, "bars"):
                for s, rows in bars.items():
                    A = out.setdefault(s, np.full((144, 5), np.nan, np.float32))
                    for b in rows:
                        k = (int(datetime.fromisoformat(b["t"].replace("Z", "+00:00")).timestamp()) - t0) // 300
                        if 0 <= k < 144:
                            A[k] = (b["o"], b["h"], b["l"], b["c"], b["v"])
        return d, out
    with ThreadPoolExecutor(10) as ex:
        return dict(ex.map(one, sorted(ev.items())))


def news(ev):
    def one(x):
        d, L = x
        D = date.fromordinal(d)
        op = datetime(D.year, D.month, D.day, 9, 30, tzinfo=NY)
        back = 3 if D.weekday() == 0 else 1
        t0 = datetime(D.year, D.month, D.day, 16, tzinfo=NY) - timedelta(days=back)
        out = defaultdict(list)
        want = {e[0] for e in L}
        ss = sorted(want)
        for i in range(0, len(ss), 50):
            q = dict(symbols=",".join(ss[i:i + 50]), limit=50, sort="asc", include_content="false",
                     start=t0.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                     end=op.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
            for n, rows in enumerate(pages("https://data.alpaca.markets/v1beta1/news", q, "news")):
                for a in rows:
                    for s in set(a["symbols"]) & want:
                        if len(a["symbols"]) <= 5:   # lange lister er kun markedsoversigter
                            out[s].append(a["headline"])
                if n >= 5:
                    break
        return d, dict(out)
    with ThreadPoolExecutor(10) as ex:
        return dict(ex.map(one, sorted(ev.items())))


def main():
    os.makedirs(DIR, exist_ok=True)
    A = saved("aktier", assets)
    print(len(A), "aktier, heraf afnoterede:", sum(x[1] == "inactive" for x in A.values()), flush=True)
    syms = sorted(A)
    adj = saved("dag_split", lambda: daily(syms, "split"))
    raw = saved("dag_raa", lambda: daily([s for s in syms if s in adj], "raw"))
    print(len(adj), "med kurser, heraf afnoterede:", sum(A[s][1] == "inactive" for s in adj), flush=True)
    ev = saved("spring", lambda: events(raw, adj))
    print(sum(map(len, ev.values())), "kursspring på", len(ev), "dage", flush=True)
    saved("minutter", lambda: intraday(ev))
    p = f"{DIR}/nyheder.pkl"
    if os.path.exists(p) and not any(pickle.load(open(p, "rb")).values()):
        os.remove(p)   # en tom hentning må ikke genbruges
    for q in (dict(symbols="AAPL", start="2024-05-01T20:00:00Z", end="2024-05-03T13:30:00Z"),
              dict(symbols="AAPL", start="2024-05-01T20:00:00Z", end="2024-05-03T13:30:00Z", include_content="false", sort="asc", limit=50),
              dict(symbols="AAPL,TSLA", start="2024-05-01T20:00:00Z", end="2024-05-03T13:30:00Z"),
              dict(symbols="AAPL,ZZZZQ", start="2024-05-01T20:00:00Z", end="2024-05-03T13:30:00Z"),
              dict(symbols="AAPL")):
        d = api("https://data.alpaca.markets/v1beta1/news?" + urllib.parse.urlencode(q))
        print("nyhedsprøve", q, "->", {k: len(v) if isinstance(v, list) else bool(v) for k, v in d.items()}, flush=True)
    if os.environ.get("KUN_PROEVE"):
        return
    saved("nyheder", lambda: news(ev))


if __name__ == "__main__":
    main()
