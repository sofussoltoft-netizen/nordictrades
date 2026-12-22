"""Short-forsøget: spiller på fald i aktier, der åbner mindst 50 % oppe. Kører for sig selv ved siden af de andre bots.

Reglen er låst 2026-12-22 (se README). Den afgøres én gang om dagen, når børsen er lukket.
Lånegebyret for aktien er ukendt, derfor føres der tre regnskaber med hver sit gebyr.
"""
import csv
import json
import re
import sys
import time
import urllib.parse
from datetime import date, datetime, timedelta, timezone

import numpy as np
from . import config as C
from .data import NY, alpaca_headers, get

START = "2026-12-23"
GAP, MIN_PX, MAX_PX, MIN_DV, MIN_PREMARKET = .5, 1, 50, 2e5, 1e6
RISE, STOP, STOP_SLIP, SLOTS = 1.15, .6, .02, 2
OPEN, LAST_SIGNAL = 66, 48          # gitteret starter 04:00 i 5-minutters barer, så 66 er 09:30
LOANS = {"short-1": 0.0, "short-2": .02, "short-3": .05}
COLS = ["dag", "sym", "spring", "ind", "ud", "salg", "koeb", "omsaetning", "kan_laanes", "aarsag"]
SKIP = re.compile(r"\b(ETF|ETN|Fund|Funds|ProShares|Direxion|iShares|SPDR|Warrants?|Units?|Rights?|Preferred|Notes?|Debentures?|"
                  r"Depositary Shares, each|T-Rex|GraniteShares|Tradr|Defiance|Leverage Shares|YieldMax|2X|3X)\b", re.I)


def slip(px, dv):
    """Halvt spread og glidning (skøn): dyrere for billige og lidt handlede aktier."""
    return (.0015 if dv < 2e7 else .0007) + .003 * (dv < 2e6) + .005 / px


def fee(v, px):
    return min(max(C.IB_MIN, C.IB_PER_SHARE * v / px), C.IB_MAX_PCT * v)


def signal(a, last):
    """Bar, hvis åbning der sælges i: første luk under dagens snitpris, efter at aktien har været 15 % over åbningen."""
    vwap = np.cumsum(a[OPEN:, 4] * a[OPEN:, :4].mean(1)) / np.maximum(np.cumsum(a[OPEN:, 4]), 1)
    top = np.maximum.accumulate(a[OPEN:, 1])
    ok = (a[OPEN:, 3] < vwap) & (top > a[OPEN, 0] * RISE)
    w = np.flatnonzero(ok[3:LAST_SIGNAL])
    k = OPEN + 4 + int(w[0]) if len(w) else None
    return k if k is not None and k < last - 3 else None


def cover(a, k, last):
    """(bar, kurs, årsag) for tilbagekøbet."""
    hi = a[k, 0] * (1 + STOP)
    for j in range(k, last + 1):
        if a[j, 1] >= hi:
            return j, max(a[j, 0], hi) * (1 + STOP_SLIP), "stop"
    return last, a[last, 3], "dagen slut"


def day_trades(events, minutes, last=143):
    """events: {aktie: (spring, omsætning)}. Højst to handler: de første signaler, mest handlede før åbning først."""
    L = []
    for s, (gap, dv) in events.items():
        a = minutes.get(s)
        if a is None or np.isnan(a[OPEN:OPEN + 2, 3]).any():
            continue
        a = a[:last + 1].astype(float)
        pm = float(np.nansum(a[:OPEN, 3] * a[:OPEN, 4]))
        if pm < MIN_PREMARKET:
            continue
        for k in range(OPEN + 1, last + 1):      # bar uden handel
            if np.isnan(a[k, 3]):
                a[k, :4], a[k, 4] = a[k - 1, 3], 0
        k = signal(a, last)
        if k is not None:
            j, px, why = cover(a, k, last)
            L.append((k, -pm, dict(sym=s, spring=gap, ind=k, ud=j, salg=a[k, 0], koeb=px, omsaetning=dv, aarsag=why)))
    return [x[2] for x in sorted(L, key=lambda x: x[:2])[:SLOTS]]


def result(t, v, loan):
    """(brutto, netto) i dollar af en short på v dollar."""
    sell, buy, dv = float(t["salg"]), float(t["koeb"]), float(t["omsaetning"])
    s, x = slip(sell, dv), buy / sell
    gross = v * (1 - x)
    return gross, v * ((1 - s) - x * (1 + s)) - fee(v, sell) - fee(v * x, buy) - v * loan


def accounts(days, trades):
    """Regner de tre regnskaber fra de gemte handler. {bot: (kurve, handler)}"""
    by = {}
    for t in trades:
        by.setdefault(t["dag"], []).append(t)
    out = {}
    for bot, loan in LOANS.items():
        eq, curve, tr = C.START_CAPITAL, [], []
        for d in days:
            v, base = eq / SLOTS, eq
            for t in by.get(d, []) if base > 40 else []:
                g, n = result(t, v, loan)
                eq += n
                tr.append(dict(dag=d, bot=bot, sym=t["sym"], ind=int(t["ind"]), ud=int(t["ud"]), koeb=float(t["koeb"]),
                               salg=float(t["salg"]), brutto=round(g, 4), netto=round(n, 4), aarsag=t["aarsag"], short=True))
            curve.append([d, round(eq, 4)])
        out[bot] = (curve, tr)
    return out


# ---------- hentning ----------

class Api:
    def __init__(self):
        self.hd, self.next = alpaca_headers(), 0.0

    def __call__(self, url, **q):
        wait = self.next - time.time()
        if wait > 0:
            time.sleep(wait)
        self.next = max(self.next, time.time()) + .34    # højst ca. 180 kald i minuttet
        return get(url + "?" + urllib.parse.urlencode(q), self.hd)

    def bars(self, syms, n, **q):
        out = {}
        for i in range(0, len(syms), n):
            p = dict(q, symbols=",".join(syms[i:i + n]), limit=10000, feed="sip")
            while True:
                d = self("https://data.alpaca.markets/v2/stocks/bars", **p)
                for s, rows in (d.get("bars") or {}).items():
                    out.setdefault(s, []).extend(rows)
                if not d.get("next_page_token"):
                    break
                p["page_token"] = d["next_page_token"]
        return out


def find_events(split, raw, day):
    """Kun ting, man kender ved åbning: kursspring, pris og de foregående dages omsætning."""
    ev = {}
    for s, a in split.items():
        r = raw.get(s, [])
        i = next((k for k, b in enumerate(a) if b["t"][:10] == day), None)
        if i is None or i < 10 or len(a) != len(r):
            continue
        if (date.fromisoformat(day) - date.fromisoformat(a[i - 1]["t"][:10])).days > 6:
            continue
        gap, px = a[i]["o"] / a[i - 1]["c"] - 1, r[i]["o"]
        dv = float(np.median([b["c"] * b["v"] for b in r[max(0, i - 20):i]]))
        if gap >= GAP and MIN_PX <= px <= MAX_PX and dv >= MIN_DV:
            ev[s] = (float(gap), dv)
    return ev


def fetch_day(api, day, close):
    D = date.fromisoformat(day)
    assets = {a["symbol"]: a for a in api("https://paper-api.alpaca.markets/v2/assets", asset_class="us_equity", status="active")
              if re.fullmatch(r"[A-Z]{1,5}", a["symbol"]) and a["exchange"] != "OTC" and not SKIP.search(a["name"] or "")}
    q = dict(timeframe="1Day", start=str(D - timedelta(days=45)), end=day)
    split = api.bars(sorted(assets), 200, adjustment="split", **q)
    # Først den billige sortering, så de ujusterede kurser kun hentes for få aktier.
    near = [s for s, b in split.items() if len(b) > 1 and b[-1]["t"][:10] == day and b[-1]["o"] / b[-2]["c"] - 1 >= GAP]
    ev = find_events({s: split[s] for s in near}, api.bars(near, 200, adjustment="raw", **q) if near else {}, day)
    t0 = datetime(D.year, D.month, D.day, 4, tzinfo=NY).timestamp()
    iso = lambda t: datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    minutes = {}
    for s, rows in (api.bars(sorted(ev), 60, timeframe="5Min", adjustment="raw", start=iso(t0), end=iso(close - 1)) if ev else {}).items():
        a = minutes[s] = np.full((144, 5), np.nan)
        for b in rows:
            k = int(datetime.fromisoformat(b["t"].replace("Z", "+00:00")).timestamp() - t0) // 300
            if 0 <= k < 144:
                a[k] = b["o"], b["h"], b["l"], b["c"], b["v"]
    last = int(close - t0) // 300 - 1
    out = day_trades(ev, minutes, last)
    for t in out:
        t.update(dag=day, ind=int(t0 + 300 * t["ind"]), ud=int(t0 + 300 * t["ud"]),
                 kan_laanes="let" if assets[t["sym"]].get("easy_to_borrow") else "svært")
    print("short", day, len(split), "aktier,", len(ev), "med stort spring,", len(out), "handler")
    return out


def update(data, now):
    """Afregner alle færdige børsdage, der mangler. Filen med dage viser også dage uden handler."""
    days_f, tr_f = data / "short_dage.json", data / "short_handler.csv"
    days = json.loads(days_f.read_text()) if days_f.exists() else []
    trades = list(csv.DictReader(tr_f.open())) if tr_f.exists() else []
    if alpaca_headers():
        api = Api()
        since = max(days) if days else START
        today = datetime.fromtimestamp(now, NY).date()
        cal = api("https://paper-api.alpaca.markets/v2/calendar", start=since, end=str(today)) if str(today) >= since else []
        for x in cal:
            D = date.fromisoformat(x["date"])
            close = datetime(D.year, D.month, D.day, int(x["close"][:2]), int(x["close"][-2:]), tzinfo=NY).timestamp()
            if x["date"] in days or x["date"] < START or now < close + 30 * 60:
                continue
            new = fetch_day(api, x["date"], close)
            with tr_f.open("a", newline="") as f:
                w = csv.DictWriter(f, COLS, lineterminator="\n")
                if not trades and f.tell() == 0:
                    w.writeheader()
                w.writerows(new)
            trades += new
            days.append(x["date"])
            days_f.write_text(json.dumps(days) + "\n")
    return days, trades


def site_data(days, trades):
    bots = []
    for bot, (curve, tr) in accounts(days, trades).items():
        eq = curve[-1][1] if curve else C.START_CAPITAL
        bots.append(dict(id=bot, laan=LOANS[bot], saldo=eq, afkast=eq / C.START_CAPITAL - 1, kurve=curve, handler=len(tr),
                         vundet=sum(t["netto"] > 0 for t in tr)))
    recent = [dict(t, spring=float(t["spring"]), salg=float(t["salg"]), koeb=float(t["koeb"]), ind=int(t["ind"]), ud=int(t["ud"]),
                   resultat=result(t, 1000, .0)[1] / 1000) for t in trades]
    return dict(start=START, bots=bots, handler=sorted(recent, key=lambda t: -t["ud"])[:50], svaere=sum(t["kan_laanes"] == "svært" for t in trades))


if __name__ == "__main__":        # prøve: python -m bots.short 2026-12-18
    api = Api()
    for x in api("https://paper-api.alpaca.markets/v2/calendar", start=sys.argv[1], end=sys.argv[1]):
        D = date.fromisoformat(x["date"])
        for t in fetch_day(api, x["date"], datetime(D.year, D.month, D.day, int(x["close"][:2]), int(x["close"][-2:]), tzinfo=NY).timestamp()):
            print(t)
