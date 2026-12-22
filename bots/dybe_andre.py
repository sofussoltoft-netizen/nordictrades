"""Runde 38: findes de skødesløse salg også på andre børser, som danskere kan bruge? Dybe købsbud koster kun gebyr, når de rammes, så her betyder et gebyr på 0,1-0,4 % mindre.
Det seneste døgns handler på Kraken, Bitvavo, OKX (EU), Coinbase, Bitstamp og til sammenligning Revolut X. Et salg tæller, når det ligger mindst d under den LAVESTE kurs på Binance i samme og forrige minut (med børsens normale skævhed).
Så måles det, hvad mønten er værd på Binance 1, 5 og 30 minutter efter. Kun samlede tal."""
import json
import os
import time
import urllib.parse
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from . import revolutx as rx

NU = int(time.time()) // 60 * 60 - 120; FRA = NU - 86400; T0 = time.time(); GRAENSE = float(os.environ.get("MIN", 25)) * 60
STORE = {"BTC", "ETH", "SOL", "XRP", "USDC", "USDT", "EURC", "EUR", "USD", "GBP", "DAI", "PYUSD", "USDS", "RLUSD", "USDG", "PAXG", "XAUT", "FDUSD", "TUSD", "USD1", "EURI", "EURR", "USDR", "USDE", "USDP", "WBTC", "CBBTC", "CBETH", "WBETH", "STETH"}
D = (.005, .01, .02, .03, .05)


def hent(u, pause=0., **q):
    for k in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(u + ("?" + urllib.parse.urlencode(q) if q else ""), headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"}), timeout=20) as r: x = json.load(r)
            time.sleep(pause); return x
        except Exception as e:
            fejl = e; time.sleep(2 + 3 * k)
    raise RuntimeError(repr(fejl)[:120])


def binance():
    """{mønt: (lavest, luk) pr. minut} i USDT for mønter med lille spread."""
    B = hent("https://data-api.binance.vision/api/v3/ticker/bookTicker"); fine = [x["symbol"] for x in B if x["symbol"].endswith("USDT") and float(x["bidPrice"]) > 0 and float(x["askPrice"]) / float(x["bidPrice"]) - 1 <= .005]
    def en(s):
        L = []
        for a in (FRA - 600, FRA - 600 + 60000):
            try: L += hent("https://data-api.binance.vision/api/v3/klines", symbol=s, interval="1m", startTime=a * 1000, limit=1000)
            except RuntimeError: return s, None
        n = 86400 // 60 + 60; lav, luk = np.full(n, np.nan), np.full(n, np.nan)
        for x in L:
            i = (x[0] // 1000 - FRA + 600) // 60
            if 0 <= i < n: lav[i], luk[i] = float(x[3]), float(x[4])
        return s, (lav, luk)
    with ThreadPoolExecutor(8) as ex: return {s[:-4]: v for s, v in ex.map(en, fine) if v is not None and np.isfinite(v[1]).sum() > 1000}


# hver børs: liste over (navn, mønt, valuta) og handler [(tid, kurs, mængde, solgte nogen?)] det seneste døgn
def kraken():
    P = hent("https://api.kraken.com/0/public/AssetPairs")["result"]; om = {"XBT": "BTC", "XDG": "DOGE"}
    L = [(k, om.get(v["wsname"].split("/")[0], v["wsname"].split("/")[0]), v["wsname"].split("/")[1]) for k, v in P.items() if v.get("wsname") and v.get("status", "online") == "online"]
    def h(k):
        ud, s = [], str(FRA * 10**9)
        for _ in range(12):
            r = hent("https://api.kraken.com/0/public/Trades", 1., pair=k, since=s, count=1000); r = r.get("result", {}); x = next((v for n, v in r.items() if n != "last"), []); ud += [(float(a[2]), float(a[0]), float(a[1]), a[3] == "s") for a in x]
            if len(x) < 1000: break
            s = r["last"]
        return ud
    return L, h


def bitvavo():
    L = [(x["market"], x["base"], x["quote"]) for x in hent("https://api.bitvavo.com/v2/markets") if x["status"] == "trading"]
    def h(k):
        ud, til = [], NU * 1000
        for _ in range(12):
            x = hent(f"https://api.bitvavo.com/v2/{k}/trades", .35, limit=1000, start=FRA * 1000 + 120_000, end=til); ud += [(a["timestamp"] / 1000, float(a["price"]), float(a["amount"]), a["side"] == "sell") for a in x]
            if len(x) < 1000: break
            til = min(a["timestamp"] for a in x) - 1
        return ud
    return L, h


def okx():
    L = [(x["instId"], x["baseCcy"], x["quoteCcy"]) for x in hent("https://eea.okx.com/api/v5/public/instruments", instType="SPOT")["data"] if x["state"] == "live"]
    def h(k):
        ud, til = [], NU * 1000
        for _ in range(40):
            x = hent("https://eea.okx.com/api/v5/market/history-trades", .12, instId=k, type=2, after=til, limit=100)["data"]; ud += [(int(a["ts"]) / 1000, float(a["px"]), float(a["sz"]), a["side"] == "sell") for a in x]
            if len(x) < 100 or int(x[-1]["ts"]) < FRA * 1000: break
            til = int(x[-1]["ts"])
        return ud
    return L, h


def coinbase():
    L = [(x["id"], x["base_currency"], x["quote_currency"]) for x in hent("https://api.exchange.coinbase.com/products") if x["status"] == "online" and not x.get("trading_disabled")]
    from datetime import datetime
    def h(k):
        ud, q = [], {}
        for _ in range(12):
            x = hent(f"https://api.exchange.coinbase.com/products/{k}/trades", .15, limit=1000, **q); ud += [(datetime.fromisoformat(a["time"].replace("Z", "+00:00")).timestamp(), float(a["price"]), float(a["size"]), a["side"] == "buy") for a in x]          # side er den, der lå i bogen
            if len(x) < 1000 or ud[-1][0] < FRA: break
            q = dict(after=x[-1]["trade_id"])
        return ud
    return L, h


def bitstamp():
    L = [(x["url_symbol"], *x["name"].split("/")) for x in hent("https://www.bitstamp.net/api/v2/trading-pairs-info/") if x.get("trading", "Enabled") == "Enabled"]
    return L, lambda k: [(int(a["date"]), float(a["price"]), float(a["amount"]), a["type"] == "1") for a in hent(f"https://www.bitstamp.net/api/v2/transactions/{k}/", .1, time="day")]


def revolut():
    """Alle par på én gang."""
    ud, q = defaultdict(list), dict(start_date=FRA * 1000, end_date=NU * 1000, limit=100)
    for _ in range(1100):
        r = rx.revolut("/trades/all", **q)
        for x in r.get("data", []): ud[x["symbol"].replace("-", "/")].append((x["timestamp"] / 1000, float(x["price"]), float(x["quantity"]), x["side"] != "buy"))
        q["cursor"] = (r.get("metadata") or {}).get("next_cursor")
        if not q["cursor"] or time.time() - T0 > GRAENSE: break
    return [(k, *k.split("/")) for k in ud], lambda k: ud[k]


BOERSER = {"Kraken": kraken, "Bitvavo": bitvavo, "OKX EU": okx, "Coinbase": coinbase, "Bitstamp": bitstamp, "Revolut X": revolut}


def maal(navn, B):
    try: L, h = BOERSER[navn]()
    except Exception as e: return print("DA", navn, "kunne ikke hentes:", repr(e)[:200], flush=True)
    eur = B["EUR"][1]; L = [x for x in L if x[1] in B and x[1] not in STORE and x[2] in ("EUR", "USD", "USDC", "USDT")]; R = defaultdict(list); n = oms = fejl = brugt = 0
    for k, m, v in L:
        if time.time() - T0 > GRAENSE + 300: break
        try: x = np.array([a for a in h(k) if FRA <= a[0] < NU], float)
        except Exception as e: fejl += 1; (fejl < 3 and print("DA", navn, k, "fejl", repr(e)[:150], flush=True)); continue
        if len(x) < 10: continue
        lav, luk = B[m]; fx = 1 / eur if v == "EUR" else np.ones(len(luk)); i = ((x[:, 0] - FRA + 600) // 60).astype(int); kurs = luk * fx; sk = np.nanmedian(x[:, 1] / kurs[i]); usd = x[:, 1] * x[:, 2] * (np.nanmedian(eur) if v == "EUR" else 1); brugt += 1; n += len(x); oms += usd.sum()
        if not abs(sk - 1) < .02: continue
        bund = np.fmin(lav[i], lav[i - 1]) * fx[i] * sk
        for d in D:
            bud = bund * (1 - d); ok = (x[:, 3] > 0) & (x[:, 1] < bud)
            for t in np.unique(i[ok]):
                z = ok & (i == t); b = bud[z][0]; R[d].append((k, usd[z].sum(), *(kurs[min(t + s, len(kurs) - 1)] * sk / b - 1 for s in (1, 5, 30))))
    print("DA %-9s %d par prøvet, %d i brug, %d handler, %.1f mio. USD på et døgn, %d fejl | sek. %.0f" % (navn, len(L), brugt, n, oms / 1e6, fejl, time.time() - T0), flush=True)
    for d in D:
        r = R[d]
        if not r: print("DA %-9s %.1f%%: ingen" % (navn, 100 * d), flush=True); continue
        u = np.array([a[1] for a in r]); e = np.array([a[2:] for a in r]); w = np.minimum(u, 29.); p = defaultdict(float)
        for a, ww in zip(r, w): p[a[0]] += ww
        print("DA %-9s %.1f%%: %d minutter i %d par, %.0f USD i alt (median %.1f), højst 29 USD pr. gang %.0f USD | værd efter 1/5/30 min %+.2f/%+.2f/%+.2f%% (vægtet), median %+.2f, i plus %.0f%% | gevinst før gebyr %+.2f USD pr. døgn, med 0,5%% i gebyrer %+.2f | mest %s" % (navn, 100 * d, len(r), len(p), u.sum(), np.median(u), w.sum(), *(100 * np.nansum(w * e[:, s]) / w.sum() for s in range(3)), 100 * np.nanmedian(e[:, 0]), 100 * np.nanmean(e[:, 0] > 0), np.nansum(w * e[:, 0]), np.nansum(w * (e[:, 0] - .005)), " ".join("%s %.0f" % z for z in sorted(p.items(), key=lambda z: -z[1])[:4])), flush=True)


if __name__ == "__main__":
    B = binance(); print("DA Binance:", len(B), "mønter | sek. %.0f" % (time.time() - T0), flush=True)
    with ThreadPoolExecutor(6) as ex: list(ex.map(lambda n: maal(n, B), os.environ.get("KUN", ";".join(BOERSER)).split(";")))
