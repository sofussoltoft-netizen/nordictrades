"""Henter 5-minutters kurser. Krypto: Binances åbne markedsdata. Aktier: Alpaca (alle børser, 16 min forsinket)."""
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
from . import config as C
from .market import Market

NY = ZoneInfo("America/New_York")
BAR = C.BAR_MIN * 60


def get(url, headers=None):
    for i in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers or {}), timeout=30) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or i == 5:
                raise RuntimeError(f"HTTP {e.code} fra {urllib.parse.urlsplit(url).netloc}") from None
        except (urllib.error.URLError, TimeoutError):
            if i == 5:
                raise
        time.sleep(3 * 2 ** i)


def tables(bars, syms, grid):
    """bars: {sym: {ts: (o,h,l,c,v)}} -> tabeller. En manglende bar bliver til en bar uden handel."""
    T, N = len(grid), len(syms)
    o, h, l, c, v = (np.full((T, N), np.nan) for _ in range(5))
    for n, s in enumerate(syms):
        b, last = bars[s], None
        if not b:
            raise RuntimeError(f"Ingen kurser for {s}")
        first = b[min(b)][0]
        for t, ts in enumerate(grid):
            x = b.get(int(ts))
            if x is None:
                p = last if last is not None else first
                x = (p, p, p, p, 0.0)
            o[t, n], h[t, n], l[t, n], c[t, n], v[t, n] = x
            last = x[3]
    return o, h, l, c, v


def crypto_market(bars, start, end):
    """start/end i unix-sekunder, end er udelukket og må kun dække færdige barer."""
    grid = np.arange(start, end, BAR)
    day = grid // 86400
    mso = (grid % 86400) // 60 + C.BAR_MIN
    return Market("krypto", C.CRYPTO, grid, *tables(bars, C.CRYPTO, grid), day - day[0], mso, 1440 - mso,
                  [date.fromtimestamp(0) + timedelta(days=int(d)) for d in np.unique(day)])


def fetch_crypto(first_day, now):
    start = int(datetime(first_day.year, first_day.month, first_day.day, tzinfo=timezone.utc).timestamp())
    end = int(now) // BAR * BAR
    bars = {}
    for s in C.CRYPTO:
        out, t = {}, start
        while t < end:
            rows = get("https://data-api.binance.vision/api/v3/klines?" + urllib.parse.urlencode(
                dict(symbol=s + "USDT", interval="5m", startTime=t * 1000, endTime=end * 1000 - 1, limit=1000)))
            if not rows:
                break
            for r in rows:
                out[r[0] // 1000] = tuple(float(x) for x in r[1:6])
            t = rows[-1][0] // 1000 + BAR
        if not out or max(out) < end - 6 * BAR:
            raise RuntimeError(f"Kurserne for {s} er ikke opdateret")
        bars[s] = out
    return crypto_market(bars, start, end)


def alpaca_headers():
    k, s = (os.environ.get(x, "").strip() for x in ("ALPACA_KEY_ID", "ALPACA_SECRET_KEY"))
    return {"APCA-API-KEY-ID": k, "APCA-API-SECRET-KEY": s} if k and s else None


def check_alpaca(hd):
    """Forklarer, hvad der er galt med nøglerne, uden at skrive noget af dem i loggen."""
    url = "https://paper-api.alpaca.markets/v2/clock"
    try:
        get(url, hd)
        return
    except RuntimeError as e:
        if "401" not in str(e) and "403" not in str(e):
            raise
    k, s = hd["APCA-API-KEY-ID"], hd["APCA-API-SECRET-KEY"]
    if s[:2] == "PK" and len(s) < len(k):
        why = "de to nøgler er byttet om"
    elif k[:2] == "AK":
        why = "det er nøgler til en rigtig konto, ikke papirkontoen"
    elif k[:2] != "PK":
        why = "ALPACA_KEY_ID ligner ikke en papirnøgle (de begynder med PK)"
    elif s == k:
        why = "den samme kode ligger i begge felter"
    elif any(ch.isspace() or ch in "\"'=:" for ch in k + s):
        why = "der er kommet ekstra tegn med (mellemrum, citationstegn eller lignende)"
    elif len(s) < 40:
        why = "ALPACA_SECRET_KEY er for kort, så den er ikke kopieret helt med"
    else:
        try:
            get("https://data.alpaca.markets/v2/stocks/bars/latest?symbols=SPY&feed=iex", hd)
            why = "de virker til kurser, men ikke til papirkontoen"
        except RuntimeError:
            why = "Alpaca kender ikke parret, så de to koder hører ikke sammen eller er slettet"
    raise RuntimeError("Alpaca afviser nøglerne: " + why)


def alpaca_bars(syms, t0, end, hd):
    bars, token = {s: {} for s in syms}, None
    iso = lambda t: datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    while True:
        q = dict(symbols=",".join(syms), timeframe="5Min", start=iso(t0), end=iso(end - 1), limit=10000,
                 adjustment="split", feed="sip")
        if token:
            q["page_token"] = token
        d = get("https://data.alpaca.markets/v2/stocks/bars?" + urllib.parse.urlencode(q), hd)
        for s, rows in (d.get("bars") or {}).items():
            for r in rows:
                ts = int(datetime.fromisoformat(r["t"].replace("Z", "+00:00")).timestamp())
                bars[s][ts] = (r["o"], r["h"], r["l"], r["c"], r["v"])
        token = d.get("next_page_token")
        if not token:
            return bars


def fetch_stocks(first_day, now):
    """Henter fra first_day til now. Lange perioder (historisk test) deles op og hentes parallelt."""
    hd = alpaca_headers()
    check_alpaca(hd)
    end = (int(now) - 16 * 60) // BAR * BAR
    last_day = datetime.fromtimestamp(end, NY).date()
    cal = get(f"https://paper-api.alpaca.markets/v2/calendar?start={first_day}&end={last_day}", hd)
    syms = C.STOCKS + C.INDEX
    t0 = int(datetime(first_day.year, first_day.month, first_day.day, tzinfo=NY).timestamp())
    cuts = [*range(t0, end, 45 * 86400), end]
    bars = {s: {} for s in syms}
    with ThreadPoolExecutor(3) as ex:
        for part in ex.map(lambda c: alpaca_bars(syms, c[0], c[1], hd), zip(cuts, cuts[1:])):
            for s in syms:
                bars[s].update(part[s])
    return stock_market(bars, cal, end)


def stock_market(bars, cal, end):
    syms = C.STOCKS + C.INDEX
    grid, sess, mso, mtc, days = [], [], [], [], []
    for x in cal:
        d = date.fromisoformat(x["date"])
        op, cl = (datetime(d.year, d.month, d.day, int(x[k][:2]), int(x[k][-2:]), tzinfo=NY).timestamp()
                  for k in ("open", "close"))
        ts = [t for t in range(int(op), int(cl), BAR) if t + BAR <= end]
        if not ts:
            continue
        for t in ts:
            grid.append(t); sess.append(len(days))
            mso.append((t + BAR - int(op)) // 60); mtc.append((int(cl) - t - BAR) // 60)
        days.append(d)
    if not grid:
        raise RuntimeError("Ingen børsdage i perioden")
    trad = np.array([s in C.STOCKS for s in syms])
    return Market("aktier", syms, np.array(grid), *tables(bars, syms, grid), np.array(sess), np.array(mso),
                  np.array(mtc), days, trad)
