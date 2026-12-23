"""Runde 49: OKX' europæiske evighedsfutures (X-Perps). Hvor meget handles der, hvor tætte er bøgerne, og sker der også skødesløse handler 1-2 % fra kursen? Kun samlede tal."""
import os
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import date

import numpy as np

from .fjern_boers import hent
from .kraken_hdl_hent import sek

O = "https://www.okx.com/api/v5/"; DAG = os.environ.get("DAG", "2026-10-13")


def handler(i, maks=60):
    """ms siden midnat, pris, antal kontrakter, side (1 køb)"""
    t0 = int(time.mktime(date.fromisoformat(DAG).timetuple())) * 1000; efter = t0 + 86400000; ud = []
    for _ in range(maks):
        d = hent(f"{O}market/history-trades?instId={i}&type=2&after={efter}&limit=100").get("data") or []; time.sleep(.35)
        if not d: return ud, True
        ud += [(int(x["ts"]) - t0, float(x["px"]), float(x["sz"]), 1 if x["side"] == "buy" else -1) for x in d]; efter = int(d[-1]["ts"])
        if efter <= t0: return [u for u in ud if u[0] >= 0], True
    return ud, False


def main():
    t0 = time.time(); I = {x["instId"]: x for x in hent(f"{O}public/instruments?instType=FUTURES").get("data", []) if "XPERP" in x["instId"]}; T = {x["instId"]: x for x in hent(f"{O}market/tickers?instType=FUTURES").get("data", []) if x["instId"] in I}
    f = lambda x: float(x or "nan"); V = {}
    for i, x in T.items(): V[i] = (f(x["vol24h"]) * f(I[i]["ctVal"]) * f(x["last"]), 100 * (f(x["askPx"]) / f(x["bidPx"]) - 1) if f(x["bidPx"]) > 0 else np.nan)
    v = np.array(list(V.values())); print("OX futures", len(I), "| handlet på et døgn i dollar: median %.0f, 25/75 %% %.0f/%.0f" % (np.nanmedian(v[:, 0]), *np.nanpercentile(v[:, 0], (25, 75))), "| over 100.000: %d, over 1 mio.: %d" % ((v[:, 0] > 1e5).sum(), (v[:, 0] > 1e6).sum()), "| spread nu: median %.3f%%, 25/75 %% %.3f/%.3f, over 0,3 %%: %d" % (np.nanmedian(v[:, 1]), *np.nanpercentile(v[:, 1], (25, 75)), (v[:, 1] > .3).sum()), flush=True)
    s = sorted(V, key=lambda i: -np.nan_to_num(V[i][0])); print("OX mest handlede", [(i.split("-")[0], round(V[i][0] / 1e6, 1)) for i in s[:15]]); valg = [i for i in s if int(I[i]["listTime"]) / 1000 < time.mktime(date.fromisoformat(DAG).timetuple()) and V[i][0] > 2e4][8::3][:60]
    with ThreadPoolExecutor(3) as ex: H = dict(zip(valg, ex.map(handler, valg)))
    print("OX", DAG, "hentet", len(valg), "mønter, handler i alt", sum(len(h[0]) for h in H.values()), "ikke hele dagen:", sum(not h[1] for h in H.values()), "| sek", round(time.time() - t0), flush=True)
    with ProcessPoolExecutor(4) as ex: B = dict(zip(valg, ex.map(sek, [(i.split("-")[0], DAG) for i in valg])))
    R = []
    for i in valg:
        h, b = np.array(H[i][0]), B[i]
        if b is None or len(h) < 20: continue
        h = h[np.argsort(h[:, 0], kind="stable")]; s = np.clip((h[:, 0] // 1000).astype(int), 4, 86399); q = h[:, 1] / b[s - 4]
        for k in range(len(h)):
            w = q[max(0, k - 60):k]
            if len(w) < 10: continue
            d = h[k, 3] * (q[k] / np.median(w) - 1); R.append((valg.index(i), d, h[k, 1] * h[k, 2] * f(I[i]["ctVal"]), h[k, 3] * (h[k, 1] / np.median(w) / b[min(s[k] + 900, 86399)] - 1)))
    R = np.array(R); print("OX mønter med Binance-kurs", len(np.unique(R[:, 0])), "handler", len(R))
    for x in (.003, .005, .0075, .01, .015, .02, .03): q = R[R[:, 1] >= x]; print("OX mindst %.2f%% fra kursen: %d handler i %d mønter, median $%.0f | forsvundet efter 15 min: snit %+.2f%%" % (100 * x, len(q), len(np.unique(q[:, 0])), np.median(q[:, 2]) if len(q) else 0, 100 * q[:, 3].mean() if len(q) else 0))
    print("OX færdig", round(time.time() - t0))


if __name__ == "__main__":
    main()
