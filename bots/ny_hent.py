"""Henter data til to nye idéer. Gemmes kun i Actions' interne cache, aldrig offentligt.
upbit <del> <af>: timekurser i won fra Upbit siden 2022 og Binances futures-timekurser for de samme mønter.
deribit <BTC|ETH> <år>: alle optionshandler kl. 00.00-00.30 og 08.00-08.40 UTC i de optioner, der udløber inden for 33 timer, og dagens afregningskurs."""
import io
import json
import pickle
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

UD = Path("nydata"); UD.mkdir(exist_ok=True)
_n = [0.]


def kald(url, pause=.13):
    for f in range(8):
        time.sleep(max(0, _n[0] - time.time())); _n[0] = time.time() + pause
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"}), timeout=30) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code not in (429, 418) and e.code < 500:
                print("fejl", e.code, url[:90], flush=True); return None
        except OSError:
            pass
        time.sleep(1 + f)
    return None


def arkiv(sti):
    for f in range(4):
        try:
            with urllib.request.urlopen(f"https://data.binance.vision/{sti}", timeout=90) as r:
                z = zipfile.ZipFile(io.BytesIO(r.read())); b = z.read(z.namelist()[0]); break
        except urllib.error.HTTPError as e:
            if e.code == 404: return None
        except OSError:
            pass
        time.sleep(1 + f)
    else:
        return None
    if b[:1] == b"o": b = b[b.index(b"\n") + 1:]
    return np.loadtxt(io.BytesIO(b), delimiter=",", usecols=(0, 1, 2, 3, 4, 7), ndmin=2)


def upbit(d, af):
    M = sorted(m["market"] for m in kald("https://api.upbit.com/v1/market/all?isDetails=false") if m["market"].startswith("KRW-"))
    mdr = [f"{y}-{m:02d}" for y in range(2022, 2027) for m in range(1, 13) if f"{y}-{m:02d}" <= "2026-11"]
    ud = {}
    for s in M[d::af]:
        til, L = "2026-12-01T00:00:00Z", []
        while True:
            r = kald(f"https://api.upbit.com/v1/candles/minutes/60?market={s}&count=200&to={til}")
            if not r: break
            L += [(datetime.fromisoformat(x["candle_date_time_utc"]).replace(tzinfo=timezone.utc).timestamp(), x["opening_price"], x["high_price"], x["low_price"], x["trade_price"], x["candle_acc_trade_price"]) for x in r]
            til = r[-1]["candle_date_time_utc"] + "Z"
            if len(r) < 200 or til < "2022-01-01": break
        moent, F = s[4:], None
        for navn in (moent + "USDT", "1000" + moent + "USDT", "1000000" + moent + "USDT"):
            with ThreadPoolExecutor(8) as ex:
                X = [x for x in ex.map(lambda m: arkiv(f"data/futures/um/monthly/klines/{navn}/1h/{navn}-1h-{m}.zip"), mdr) if x is not None]
            if X: F = np.concatenate(X); break
        ud[moent] = (np.array(sorted(L)), F)
        print(s, len(L), 0 if F is None else len(F), flush=True)
    pickle.dump(ud, open(UD / f"upbit{d}.pkl", "wb"))


def deribit(val, aar):
    ms = lambda t: int(t.timestamp() * 1000)
    P = {}; o = 0
    while True:
        r = (kald(f"https://www.deribit.com/api/v2/public/get_delivery_prices?index_name={val.lower()}_usd&count=100&offset={o}") or {}).get("result", {}).get("data", [])
        P |= {x["date"]: x["delivery_price"] for x in r}; o += len(r)
        if not r: break
    ud, dag, manglede = [], datetime(aar, 1, 1, tzinfo=timezone.utc), 0
    while dag.year == aar and dag < datetime(2026, 12, 24, tzinfo=timezone.utc):
        for time_, minut in ((0, 30), (8, 40)):
            fra, til = ms(dag + timedelta(hours=time_)), ms(dag + timedelta(hours=time_, minutes=minut))
            for _ in range(30):
                r = kald(f"https://history.deribit.com/api/v2/public/get_last_trades_by_currency_and_time?currency={val}&kind=option&start_timestamp={fra}&end_timestamp={til}&count=1000&include_old=true&sorting=asc", .08)
                r = (r or {}).get("result")
                if not r: manglede += 1; break
                for x in r["trades"]:
                    n = x["instrument_name"].split("-")
                    if len(n) != 4 or "_" in n[0]: continue
                    try: ex = datetime.strptime(n[1], "%d%b%y").replace(tzinfo=timezone.utc, hour=8)
                    except ValueError: continue
                    h = (ms(ex) - x["timestamp"]) / 3.6e6
                    if 0 < h <= 33: ud.append((x["timestamp"], ms(ex), float(n[2]), 1 if n[3] == "C" else -1, 1 if x["direction"] == "buy" else -1, x["price"], x.get("mark_price") or np.nan, x["index_price"], x.get("iv") or np.nan, x["amount"]))
                if not r["has_more"] or not r["trades"]: break
                fra = r["trades"][-1]["timestamp"] + 1
        dag += timedelta(days=1)
    pickle.dump((np.array(ud), P), open(UD / f"deribit{val}{aar}.pkl", "wb"))
    print(val, aar, len(ud), "handler,", len(P), "afregninger, manglede", manglede)


def proev():
    """Hvor langt tilbage giver Deribit handler?"""
    for d in ("2021-06-01", "2023-06-01", "2024-06-01", "2024-10-20", "2024-12-01"):
        t = int(datetime.fromisoformat(d + "T08:00:00+00:00").timestamp() * 1000)
        for vaert in ("history", "www"):
            for navn, q in (("time", f"get_last_trades_by_currency_and_time?currency=BTC&kind=option&start_timestamp={t}&end_timestamp={t + 2400000}&count=1000&include_old=true&sorting=asc"),
                            ("time2", f"get_last_trades_by_currency_and_time?currency=BTC&kind=option&start_timestamp={t}&end_timestamp={t + 2400000}&count=1000"),
                            ("cur", f"get_last_trades_by_currency?currency=BTC&kind=option&start_timestamp={t}&end_timestamp={t + 2400000}&count=1000&include_old=true")):
                r = (kald(f"https://{vaert}.deribit.com/api/v2/public/{q}") or {}).get("result") or {}
                T = r.get("trades", []); print(d, vaert, navn, len(T), r.get("has_more"), T[0]["instrument_name"] if T else "", flush=True)


if __name__ == "__main__":
    t = time.time()
    if sys.argv[1] == "proev": proev(); sys.exit()
    upbit(int(sys.argv[2]), int(sys.argv[3])) if sys.argv[1] == "upbit" else deribit(sys.argv[2], int(sys.argv[3]))
    print(round(time.time() - t), "sek.")
