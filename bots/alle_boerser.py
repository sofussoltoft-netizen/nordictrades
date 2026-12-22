"""Runde 19: hvor ellers bliver bud liggende til den gamle pris? Alle bedste bud på de børser, en dansker kan bruge med lave gebyrer, hentes hvert sekund sammen med Binances.
For hver børs: hvor tit ligger et salgsbud (på futures også et købsbud) så langt fra Binance, at der er gevinst efter gebyr, hvor længe, hvor mange penge er der i det, og hvad er mønten værd bagefter? Kurserne gemmes ikke.
MIN=70"""
import json
import os
import threading
import time
import urllib.request
from collections import defaultdict

import numpy as np

MIN, STORE = float(os.environ.get("MIN", "70")), ("BTC", "ETH", "SOL", "XRP")
VALUTA = ("USDT", "USDC", "EURC", "USD", "EUR", "USDG", "USDE")
STABIL = {"USDC", "USDT", "EURC", "PAXG", "XAUT", "DAI", "USDS", "PYUSD", "RLUSD", "USDG", "FDUSD", "TUSD", "USDE", "USD1", "EUR", "USD", "GBP", "BUSD", "USDD", "EURI", "AEUR", "XUSD", "USDP"}


def hent(u):
    with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"}), timeout=8) as r:
        return json.load(r)


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.


def del_(s):
    for v in VALUTA:
        if s.endswith(v) and len(s) > len(v):
            return s[:-len(v)], v
    return None


def par(s, tegn="-"):
    a = s.split(tegn); return (a[0], a[1]) if len(a) == 2 and a[1] in VALUTA else None


KT = {}


def okx_x(grupper=("1", None, "")):
    if not KT:
        for i in hent("https://www.okx.com/api/v5/public/instruments?instType=FUTURES")["data"]:
            if "XPERP" in i["instId"] and i.get("instCategory") in grupper: KT[i["instId"]] = f(i["ctVal"]) * (f(i.get("ctMult")) or 1)
    return {(x["instId"].split("-")[0], "USD"): (f(x["bidPx"]), f(x["bidSz"]) * KT[x["instId"]], f(x["askPx"]), f(x["askSz"]) * KT[x["instId"]]) for x in hent("https://www.okx.com/api/v5/market/tickers?instType=FUTURES")["data"] if x["instId"] in KT}


BOERSER = {                                                                            # (hent, taker, maker, kan man gå kort)
    "OKX X-Perps": (okx_x, .0005, .0002, True),
    "Kraken futures": (lambda: {(x["symbol"][3:-3].replace("XBT", "BTC"), "USD"): (f(x.get("bid")), f(x.get("bidSize")), f(x.get("ask")), f(x.get("askSize"))) for x in hent("https://futures.kraken.com/derivatives/api/v3/tickers")["tickers"]
                                if x["symbol"].startswith("PF_") and x["symbol"].endswith("USD")}, .0005, .0002, True),
    "OKX spot": (lambda: {par(x["instId"]): (f(x["bidPx"]), f(x["bidSz"]), f(x["askPx"]), f(x["askSz"])) for x in hent("https://www.okx.com/api/v5/market/tickers?instType=SPOT")["data"]}, .001, .0008, False),
    "Bybit EU": (lambda: {del_(x["symbol"]): (f(x["bid1Price"]), f(x["bid1Size"]), f(x["ask1Price"]), f(x["ask1Size"])) for x in hent("https://api.bybit.eu/v5/market/tickers?category=spot")["result"]["list"]}, .001, .001, False),
    "KuCoin": (lambda: {par(x["symbol"]): (f(x["buy"]), f(x.get("bestBidSize")), f(x["sell"]), f(x.get("bestAskSize"))) for x in hent("https://api.kucoin.com/api/v1/market/allTickers")["data"]["ticker"]}, .001, .001, False),
    "Gate": (lambda: {par(x["currency_pair"], "_"): (f(x["highest_bid"]), f(x.get("highest_size")), f(x["lowest_ask"]), f(x.get("lowest_size"))) for x in hent("https://api.gateio.ws/api/v4/spot/tickers")}, .001, .0009, False),
    "Bitget": (lambda: {del_(x["symbol"]): (f(x["bidPr"]), f(x["bidSz"]), f(x["askPr"]), f(x["askSz"])) for x in hent("https://api.bitget.com/api/v2/spot/market/tickers")["data"]}, .001, .001, False),
    "Bitvavo": (lambda: {par(x["market"]): (f(x.get("bid")), f(x.get("bidSize")), f(x.get("ask")), f(x.get("askSize"))) for x in hent("https://api.bitvavo.com/v2/ticker/book")}, .0025, .0015, False),
    "Coinmetro": (lambda: {del_(x["pair"]): (f(x.get("bid")), 0., f(x.get("ask")), 0.) for x in hent("https://api.coinmetro.com/exchange/prices")["latestPrices"]}, .001, 0., False),
    "Bitstamp futures": (lambda: {par(x["pair"].replace("-PERP", ""), "/"): (f(x["bid"]), 0., f(x["ask"]), 0.) for x in hent("https://www.bitstamp.net/api/v2/ticker/") if "PERP" in x["pair"]}, .0004, .0002, True),
    "WhiteBIT": (lambda: {par(k, "_"): (f(x["ticker"]["bid"]), 0., f(x["ticker"]["ask"]), 0.) for k, x in hent("https://whitebit.com/api/v1/public/tickers")["result"].items()}, .001, .001, False)}
if os.environ.get("AKTIER"):                                                            # OKX' europæiske futures på aktier, råvarer og krypto mod samme futures på OKX' verdensbørs
    BOERSER = {"OKX X-Perps": (lambda: okx_x(("1", "2", "3", "4", "5", None, "")), .0005, .0002, True)}
okx_swap = lambda: {(x["instId"].split("-")[0], "USDT"): (f(x["bidPx"]), f(x["bidSz"]), f(x["askPx"]), f(x["askSz"])) for x in hent("https://www.okx.com/api/v5/market/tickers?instType=SWAP")["data"] if x["instId"].endswith("-USDT-SWAP")}
binance = lambda: {(x["symbol"][:-4], "USDT"): (f(x["bidPrice"]), f(x["bidQty"]), f(x["askPrice"]), f(x["askQty"])) for x in hent("https://data-api.binance.vision/api/v3/ticker/bookTicker") if x["symbol"].endswith("USDT")}


class Boers(threading.Thread):
    def __init__(self, navn, g, slut):
        super().__init__(daemon=True); self.navn, self.g, self.slut, self.tid, self.v, self.nr, self.fejl = navn, g, slut, [], [], None, []

    def run(self):
        i_traek = 0
        while time.time() < self.slut and i_traek < 15:
            a = time.time()
            try:
                r = self.g(); r.pop(None, None); b = time.time()
                if self.nr is None: self.nr = {p: i for i, p in enumerate(sorted(p for p, x in r.items() if x[0] > 0 and x[2] > 0))}
                m = np.zeros((len(self.nr), 4), np.float64)
                for p, x in r.items():
                    if p in self.nr: m[self.nr[p]] = x
                self.tid.append((a + b) / 2); self.v.append(m); i_traek = 0
            except Exception as e:
                self.fejl.append(repr(e)[:160]); i_traek += 1
            time.sleep(max(0, a + 1 - time.time()))


def loebende(v, n, mindst):
    ud = np.full(v.shape, np.nan)
    for k in range(mindst, len(v), 20):
        ud[k:k + 20] = np.nanmedian(v[max(0, k - n):k], 0)
    return ud


def main():
    t0 = time.time(); slut = t0 + 60 * MIN; bi = Boers("Binance", okx_swap if os.environ.get("AKTIER") else binance, slut); T = [Boers(n, v[0], slut) for n, v in BOERSER.items()]
    for t in (bi, *T): t.start()
    for t in (bi, *T): t.join()
    analyse(bi, T)


def analyse(bi, T):
    bt, bv = np.array(bi.tid), np.array(bi.v); print("AB Binance", len(bt), "billeder,", len(bi.nr), "mønter, fejl", len(bi.fejl), bi.fejl[:2], flush=True); bm = np.where(bv[:, :, 0] > 0, (bv[:, :, 0] + bv[:, :, 2]) / 2, np.nan)
    for b in T:
        _, taker, maker, kort = BOERSER[b.navn]
        if len(b.tid) < 900:
            print("AB", b.navn, "virker ikke:", len(b.tid), "billeder,", b.fejl[:2], flush=True); continue
        tid, V = np.array(b.tid), np.array(b.v); ix = np.maximum(np.searchsorted(bt, tid, side="right") - 1, 0); frisk = tid - bt[ix] < 3
        P = [p for p in b.nr if p[0] not in STABIL and (p[0], "USDT") in bi.nr and any((s, p[1]) in b.nr for s in STORE)]; j = [b.nr[p] for p in P]
        bid, bs, ask, as_ = (V[:, j, k] for k in range(4)); ok0 = (bid > 0) & (ask > bid) & frisk[:, None]; mid = np.where(ok0, (bid + ask) / 2, np.nan)
        basis = {}
        with np.errstate(all="ignore"):
            for v in {p[1] for p in P}:
                r = np.nanmedian([(V[:, b.nr[(s, v)], 0] + V[:, b.nr[(s, v)], 2]) / 2 / bm[ix, bi.nr[(s, "USDT")]] for s in STORE if (s, v) in b.nr], 0); basis[v] = np.array([np.nanmedian(r[max(0, k - 60):k + 1]) for k in range(len(r))])
            F = np.stack([bm[ix, bi.nr[(p[0], "USDT")]] * basis[p[1]] for p in P], 1); skaev = loebende(mid / F - 1, 10800, 600); h = loebende((ask - bid) / mid / 2, 10800, 600); M = F * (1 + skaev)
            grund = ok0 & (np.abs(skaev) < .01) & (h < .01)
        usd = {"USD": 1., "USDT": 1., "USDC": 1., "EUR": 1.16, "EURC": 1.16}; u = np.array([usd.get(p[1], 1.) for p in P]); timer = (tid[-1] - tid[600]) / 3600
        print("AB %s: %d billeder, %d par med Binance-kurs, halvt spread median %.3f%%, fejl %d %s" % (b.navn, len(tid), len(P), 100 * np.nanmedian(h), len(b.fejl), b.fejl[:1]), flush=True)
        for side in ("salgsbud", "købsbud") if kort else ("salgsbud",):
            pris, st = (ask, as_) if side == "salgsbud" else (bid, bs); z = 1 if side == "salgsbud" else -1
            with np.errstate(all="ignore"):
                netto = z * (M / pris - 1) - taker - maker
            for g in (.001, .002, .004):
                ok = grund & (netto > g); E = []; hvem = defaultdict(float)
                for q in np.flatnonzero(ok[600:].any(0)):
                    k = 601
                    while k < len(tid) - 2:
                        if ok[k, q] and ok[k - 1, q] and z * (pris[k + 1, q] / pris[k, q] - 1) <= 1e-6 and pris[k + 1, q] > 0:
                            e = k + 1
                            while e < len(tid) - 1 and pris[e, q] > 0 and z * (pris[e, q] / pris[k, q] - 1) <= 1e-6: e += 1
                            fr = [np.searchsorted(tid, tid[k] + s) for s in (60, 300, 900)]; bagefter = [z * (mid[i, q] / pris[k + 1, q] - 1) - taker - maker if i < len(tid) else np.nan for i in fr]
                            kr = st[k + 1, q] * pris[k + 1, q] * u[q]; E.append((netto[k, q], tid[e] - tid[k], kr, *bagefter)); hvem[P[q][0] + "/" + P[q][1]] += np.nan_to_num(bagefter[1]) * min(kr or 36, 36); k = max(e, k + 30)
                        k += 1
                if not E:
                    print("AB   %s %s over %.1f%% netto: ingen" % (b.navn, side, 100 * g), flush=True); continue
                e = np.array(E); st_ = e[:, 2].copy(); st_[st_ == 0] = np.nan
                with np.errstate(all="ignore"):
                    tj = [np.nansum(np.nan_to_num(e[:, 4]) * np.fmin(np.where(np.isnan(st_), l, st_), l)) / timer for l in (36., 181.)]
                    print("AB   %s %s over %.1f%% netto: %.1f i timen, ligger median %.0f s, median %.0f USD | netto nu %+.2f%%, midten efter 1/5/15 min %+.2f/%+.2f/%+.2f%% (median %+.2f, plus %.0f%%) | gevinst i timen ved salg til midten efter 5 min: %.2f USD (1.000 kr.), %.2f USD (5.000 kr.) | mest: %s" % (
                        b.navn, side, 100 * g, len(e) / timer, np.median(e[:, 1]), np.nanmedian(st_) if np.isfinite(st_).any() else 0, 100 * e[:, 0].mean(), *(100 * np.nanmean(e[:, i]) for i in (3, 4, 5)), 100 * np.nanmedian(e[:, 4]), 100 * np.nanmean(e[:, 4] > 0), *tj,
                        " ".join("%s %.2f" % x for x in sorted(hvem.items(), key=lambda x: -x[1])[:4])), flush=True)
                if os.environ.get("AKTIER"):
                    print("AB      pr. mønt eller aktie:", " ".join("%s %+.2f" % x for x in sorted(hvem.items(), key=lambda x: -abs(x[1]))[:40]), flush=True)


if __name__ == "__main__":
    main()
