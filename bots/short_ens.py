import json, os
from datetime import date
import numpy as np
from . import short as S, short_live as L
from .data import get, alpaca_headers
from .short_laas import VALGT
from .smaa_hent import saved
ev, mi = saved("spring", dict), saved("minutter", dict)
n = bad = 0; kendt = {}
for d in sorted(ev):
    if date.fromordinal(d).year < 2021: continue
    e = {x[0]: (x[1], x[3]) for x in ev[d] if x[1] >= .5}
    T = L.day_trades(e, {s: a for s, a in mi.get(d, {}).items() if s in e})
    E = S.load({d: ev[d]}, mi, {}, range(2021, 2027))
    _, r = S.test(E, VALGT, "normal")
    mine = [L.result(t, S.CAP / 2, 0)[1] / (S.CAP / 2) for t in T]
    n += len(mine); kendt[str(date.fromordinal(d))] = [t["sym"] for t in T]
    # testen nulstiller ikke pengene inden for dagen, men gebyret afhænger lidt af beløbet
    if len(mine) != len(r) or (len(r) and np.abs(np.array(mine) - r[:, 1]).max() > .002): bad += 1; print("FORSKEL", date.fromordinal(d), mine, r[:, 1])
print("ENS: handler", n, "dage med forskel", bad)
api = L.Api()
for day in [d for d in sorted(kendt) if kendt[d]][-3:]:
    c = api("https://paper-api.alpaca.markets/v2/calendar", start=day, end=day)[0]["close"]; D = date.fromisoformat(day)
    close = L.datetime(D.year, D.month, D.day, int(c[:2]), int(c[-2:]), tzinfo=L.NY).timestamp()
    print("LIVE", day, [(t["sym"], t["kan_laanes"]) for t in L.fetch_day(api, day, close)], "test:", kendt[day])
for u in ("https://paper-api.alpaca.markets/v1/locates/quotes?symbols=WIMI,LIDR", "https://paper-api.alpaca.markets/v1/locates/quotes?symbol=WIMI", "https://paper-api.alpaca.markets/v2/assets/WIMI"):
    try: r = get(u, alpaca_headers()); print("LAAN", u[-40:], {k: v for k, v in r.items() if k in ("borrow_status", "easy_to_borrow", "shortable", "quotes", "symbol")} if isinstance(r, dict) else r)
    except RuntimeError as x: print("LAAN", u[-40:], x)
