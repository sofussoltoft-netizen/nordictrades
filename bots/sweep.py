"""Varianttest på krypto: vælg på en ældre periode, og kontrollér på en nyere, som ikke er brugt til valget.

    python -m bots.sweep GAMMEL_MAPPE NY_MAPPE
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import backtest as bt, config as C
from .engine import run_day
from .run import ROOT, day_slices
from .strategies import ALL

GRID = {
    "k-ema":[(12,48),(24,96),(48,192),(72,288),(96,384),(144,576)],
"k-momentum":[24,36,72,108,144,216,288], "k-staerkest":[36,72,108,144,216,288,576],
"k-rsi":[30,25,20,17.5,15,12.5,10], "k-bollinger":[2,2.5,3,3.5,4,4.5,5],
"k-vwap":[.015,.025,.035,.045,.055,.07,.09], "k-donchian":[48,96,192,288,432,576,864],
"k-nat":[180,240,300,360,420,480,600], "k-ro":[.7,.6,.5,.4,.3,.25,.2],
"k-volumen":[5,8,12,16,20,30,40], "k-krak":[.025,.035,.05,.06,.07,.085,.1],
"k-usaaben":[5,15,30,45,60,90,120], "k-btcfoerst":[.005,.0075,.01,.0125,.015,.02,.025],
"k-par":[144,288,576,864,1152,1440,2016], "k-kurv":[24,48,72,96,144,216,288]
}
JOBS = [(s, p) for s in ALL for p in GRID.get(s["id"], [])]


def one(i):
    s, p = JOBS[i]
    sig, eq, tr, daily = s["fn"](bt.MK, p), C.START_CAPITAL, [], []
    for _, a, b in day_slices(bt.MK)[C.WARMUP_DAYS["krypto"]:]:
        e = eq
        eq, t, _ = run_day(bt.MK, sig, a, b, eq, True)
        tr += t
        daily.append(eq / e - 1)
    d = np.array(daily)
    return dict(afkast=eq / C.START_CAPITAL - 1, handler=len(tr),
                t=float(d.mean() / d.std() * len(d) ** 0.5) if d.std() > 0 else 0.0)


def period(folder):
    bt.MK = bt.load(folder)
    with ProcessPoolExecutor(2) as ex:
        res = list(ex.map(one, range(len(JOBS))))
    return [str(bt.MK.days[C.WARMUP_DAYS["krypto"]]), str(bt.MK.days[-1])], res


if __name__ == "__main__":
    (d0, old), (d1, new) = period(sys.argv[1]), period(sys.argv[2])
    out = dict(valgt=d0, kontrol=d1, varianter=[dict(strategi=s["id"], variant=str(p), gammel=a, ny=b)
                                              for (s, p), a, b in zip(JOBS, old, new)])
    (ROOT / "data" / "varianttest.json").write_text(json.dumps(out, indent=1) + "\n")
