"""Varianttest: vælg på en ældre periode, og kontrollér på en nyere, som ikke er brugt til valget.

    python -m bots.sweep krypto MAPPE1 MAPPE2 ...         (Binances månedsfiler, én mappe pr. periode)
    python -m bots.sweep aktier                           (kræver nøgler til Alpaca)
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime, timedelta

import numpy as np

from . import backtest as bt, config as C, data
from .engine import run_day
from .run import ROOT, day_slices
from .strategies import ALL

STOCK_PERIODS = [(date(2024, 1, 21), date(2025, 9, 30)), (date(2025, 10, 21), date(2026, 12, 18))]
GRID = {
    "k-ema":[(12,48),(24,96),(48,192),(72,288),(96,384),(144,576)],
"k-momentum":[24,36,72,108,144,216,288], "k-staerkest":[36,72,108,144,216,288,576],
"k-rsi":[30,25,20,17.5,15,12.5,10], "k-bollinger":[2,2.5,3,3.5,4,4.5,5],
"k-vwap":[.015,.025,.035,.045,.055,.07,.09], "k-donchian":[48,96,192,288,432,576,864],
"k-nat":[180,240,300,360,420,480,600], "k-ro":[.7,.6,.5,.4,.3,.25,.2],
"k-volumen":[5,8,12,16,20,30,40], "k-krak":[.025,.035,.05,.06,.07,.085,.1],
"k-usaaben":[5,15,30,45,60,90,120], "k-btcfoerst":[.005,.0075,.01,.0125,.015,.02,.025],
"k-par":[144,288,576,864,1152,1440,2016], "k-kurv":[24,48,72,96,144,216,288],
    "k-budsnit": [.01, .02, .03, .035, .04, .045, .05, .06], "k-bududsving": [2, 3, 4, 5, 6, 8, 10],
    "k-budtrend": [0, .002, .005, .0075, .01, .015, .02], "k-budbund": [48, 96, 144, 288, 432, 576, 864],
    "k-budkrak": [.03, .04, .05, .06, .07, .08, .1], "k-budpar": [.0075, .01, .015, .02, .025, .03, .04],
    "a-vwap": [15, 30, 60, 90, 120, 180, 240], "a-sidst": [30, 60, 90, 120, 150, 180, 240],
    "a-ledere": [30, 45, 60, 90, 120, 150, 210], "a-gapfald": [.01, .015, .02, .025, .03, .04, .05],
    "a-tabere": [60, 90, 120, 150, 180, 210, 240], "a-baand": [.01, .015, .02, .025, .03, .04, .05],
    "a-orb": [15, 30, 45, 60, 90, 120, 150], "a-igaar": [1, 1.5, 2, 2.5, 3, 4, 6],
    "a-frokost": [90, 105, 120, 135, 150, 165, 180], "a-nyhedsgab": [.02, .03, .04, .05, .06, .08, .1],
    "a-volumen": [4, 6, 9, 12, 15, 20, 30], "a-kl10": [5, 10, 15, 20, 30, 45, 60],
    "a-par": [.01, .015, .02, .025, .03, .04, .05], "a-indeks": [.003, .004, .005, .006, .008, .01, .012],
    "a-sektor": [.01, .015, .02, .025, .03, .04, .05],
}
FIRST = None   # første dag, der tælles


def jobs(market):
    return [(s, p) for s in ALL if s["market"] == market for p in GRID.get(s["id"], [])]


def one(i):
    mk = bt.MK
    s, p = jobs(mk.name)[i]
    sig, eq, tr, daily = s["fn"](mk, p), C.START_CAPITAL, [], []
    for d, a, b in day_slices(mk):
        if d < FIRST:
            continue
        e = eq
        eq, t, _ = run_day(mk, sig, a, b, eq, True)
        tr += t
        daily.append(eq / e - 1)
    d = np.array(daily)
    g = [t["salg"] / t["koeb"] - 1 for t in tr]
    return dict(afkast=eq / C.START_CAPITAL - 1, handler=len(tr), brutto_pr_handel=float(np.mean(g)) if g else 0.0,
                t=float(d.mean() / d.std() * len(d) ** 0.5) if d.std() > 0 else 0.0)


def period(mk, first):
    global FIRST
    bt.MK, FIRST = mk, first
    with ProcessPoolExecutor() as ex:
        res = list(ex.map(one, range(len(jobs(mk.name))), chunksize=4))
    a = next(a for d, a, _ in day_slices(mk) if d >= first)
    n = mk.i("BTC" if mk.name == "krypto" else "SPY")
    return [str(first), str(mk.days[-1])], float(mk.c[-1, n] / mk.o[a, n] - 1), res


def markets(args):
    if args[0] == "krypto":
        for folder in args[1:]:
            mk = bt.load(folder)
            yield mk, mk.days[C.WARMUP_DAYS["krypto"]]
    else:
        for first, last in STOCK_PERIODS:
            end = datetime(last.year, last.month, last.day, 20, tzinfo=data.NY).timestamp()
            yield data.fetch_stocks(first - timedelta(days=C.WARMUP_DAYS["aktier"]), end), first


if __name__ == "__main__":
    market = sys.argv[1]
    res = [period(mk, first) for mk, first in markets(sys.argv[1:])]
    rows = [dict(strategi=s["id"], navn=s["name"], variant=str(p), res=[r[2][i] for r in res])
            for i, (s, p) in enumerate(jobs(market))]
    out = dict(marked=market, perioder=[r[0] for r in res], hold=[r[1] for r in res], varianter=rows)
    (ROOT / "data" / f"varianttest_{market}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(out["perioder"], "hold:", out["hold"])
    for r in rows:
        print("RES", r["strategi"], r["variant"].replace(" ", ""), *(
            f"{x['afkast']:+.3f} n={x['handler']} br={x['brutto_pr_handel'] * 1e4:+.1f} t={x['t']:+.2f} |" for x in r["res"]))
