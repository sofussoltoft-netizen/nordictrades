"""Henter 5-minutters kurser siden 2016 for ETF'er, der følger de ting, en dansk privatkunde kan handle billigt som CFD."""
import json
import os
from datetime import date, datetime, timedelta, timezone

import numpy as np
from . import smaa_hent as H

ETF = "SPY QQQ DIA IWM GLD SLV USO UNG FXE FXB FXY FXA TLT EWG EWU EWJ XLE XLF XLK SMH".split()
STORE = ("AAPL MSFT NVDA AMZN META GOOGL TSLA AMD NFLX AVGO INTC MU BA DIS JPM BAC C GS WMT XOM CVX PFE JNJ KO UBER SHOP COIN PLTR MSTR ROKU SNAP "
         "PYPL QCOM CRM ORCL ADBE CSCO F GM CCL AAL DAL UAL NKE SBUX BABA NIO MARA RIOT SQ GME AMC").split()


def hent(syms, y):
    """{dag: {aktie: (78,5)}} for børsens åbningstid, justeret for split."""
    out = {}
    end = min(date(y + 1, 1, 1), date(2026, 12, 19))
    cuts = [date(y, m, 1) for m in range(1, 13) if date(y, m, 1) < end] + [end]

    def one(x):
        (a, b), ss = x
        r = {}
        q = dict(symbols=",".join(ss), timeframe="5Min", limit=10000, adjustment="split", feed="sip", start=f"{a}T09:00:00Z", end=f"{b}T01:00:00Z")
        for bars in H.pages("https://data.alpaca.markets/v2/stocks/bars", q, "bars"):
            for s, rows in bars.items():
                for v in rows:
                    t = datetime.fromisoformat(v["t"].replace("Z", "+00:00")).astimezone(H.NY)
                    k = (t.hour * 60 + t.minute - 570) // 5
                    if 0 <= k < 78:
                        r.setdefault(t.date().toordinal(), {}).setdefault(s, np.full((78, 5), np.nan, np.float32))[k] = v["o"], v["h"], v["l"], v["c"], v["v"]
        return r
    jobs = [(c, syms[i:i + 10]) for c in zip(cuts, cuts[1:]) for i in range(0, len(syms), 10)]
    with H.ThreadPoolExecutor(8) as ex:
        for r in ex.map(one, jobs):
            for d, x in r.items():
                out.setdefault(d, {}).update(x)
    return out


def main():
    os.makedirs("smaadata/b", exist_ok=True)
    H.DIR = "smaadata/b"
    for navn, syms in (("etf", ETF), ("store", STORE)):
        for y in range(2016, 2027):
            H.saved(f"{navn}{y}", lambda: hent(syms, y))
    H.saved("kalender", lambda: {x["date"]: x["close"] for x in H.api("https://paper-api.alpaca.markets/v2/calendar?start=2016-01-01&end=2026-12-18")})


if __name__ == "__main__":
    main()
