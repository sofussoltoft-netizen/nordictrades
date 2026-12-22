"""Runde 24: optioner, der udløber samme dag. Henter minutkurser for alle kontrakter tæt på dagens kurs, hver handelsdag siden februar 2024 (Alpaca).
UNDER: SPXW (S&P 500-indekset; en tiendedel så stor hedder XSP), QQQ, SPY, IWM eller en aktie. Gemmes kun i Actions' interne cache.

    UNDER=SPXW TRIN=5 AF=SPY GANGE=10.03 python -m bots.opt_hent"""
import os
import pickle
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import numpy as np

from .data import NY

os.environ["MAPPE"] = "revxdata"
from . import smaa_hent as H

U, AF, TRIN, GANGE = os.environ["UNDER"], os.environ.get("AF", os.environ["UNDER"]), float(os.environ.get("TRIN", 1)), float(os.environ.get("GANGE", 1))
FRA, TIL, HVER = os.environ.get("FRA", "2024-02-01"), os.environ.get("TIL", "2026-12-21"), int(os.environ.get("HVER", 1))
BREDDE, LOFT = float(os.environ.get("BREDDE", .012)), int(os.environ.get("LOFT", 200))
D = "https://data.alpaca.markets/"


def minut(t):
    x = datetime.fromisoformat(t.replace("Z", "+00:00")).astimezone(NY)
    return str(x.date()), x.hour * 60 + x.minute - 570


def under(kal):
    ud, maaneder = {}, sorted({d[:7] for d in kal})
    def en(m):
        a = [d for d in kal if d[:7] == m]; r = {}
        for bars in H.pages(D + "v2/stocks/bars", dict(symbols=AF, timeframe="1Min", start=a[0] + "T08:00:00Z", end=a[-1] + "T22:00:00Z", limit=10000, adjustment="raw", feed="sip"), "bars"):
            for x in bars.get(AF, []):
                d, i = minut(x["t"])
                if -330 <= i < 390: r.setdefault(d, []).append((i, x["o"], x["h"], x["l"], x["c"], x["v"]))
        return r
    with ThreadPoolExecutor(4) as ex:
        for r in ex.map(en, maaneder): ud.update(r)
    return {d: np.array(v) for d, v in ud.items()}


def main():
    os.makedirs("revxdata", exist_ok=True); t0 = time.time()
    kal = H.saved("kalender_opt", lambda: {x["date"]: x["close"] for x in H.api(f"https://paper-api.alpaca.markets/v2/calendar?start={FRA}&end={TIL}")})
    S = H.saved(f"minut_{AF}", lambda: under(kal)); dage = [d for d in sorted(kal) if d in S][::HVER]; print("OH", U, len(kal), "dage i kalenderen,", len(dage), "hentes | sek.", round(time.time() - t0), flush=True)
    bred = {}
    for i, d in enumerate(dage):
        x = S[d][S[d][:, 0] >= 0]; bred[d] = (x[:, 2].max() - x[:, 3].min()) / x[0, 1]
    def en(i):
        d = dage[i]; f = f"revxdata/o_{U}_{d}.npz"
        if os.path.exists(f): return 0
        x = S[d][S[d][:, 0] >= 0]; lo, hi = x[:, 3].min() * GANGE, x[:, 2].max() * GANGE; m = max(BREDDE, 1.5 * np.mean([bred[e] for e in dage[max(0, i - 5):i]] or [bred[d]]))
        K = np.arange(np.floor(lo * (1 - m) / TRIN), np.ceil(hi * (1 + m) / TRIN) + 1) * TRIN; e = .002
        L = [(k, t) for k in K for t in (0, 1) if (k >= lo * (1 - e) if t == 0 else k <= hi * (1 + e))]
        if len(L) > LOFT: mid = (lo + hi) / 2; L = sorted(L, key=lambda z: abs(z[0] - mid))[:LOFT]
        navn = {f"{U}{d[2:].replace('-', '')}{'CP'[t]}{round(k * 1000):08d}": (k, t) for k, t in L}; R = []; N = [*navn]
        for a in range(0, len(N), 100):
            for bars in H.pages(D + "v1beta1/options/bars", dict(symbols=",".join(N[a:a + 100]), timeframe="1Min", start=d + "T13:00:00Z", end=d + "T21:30:00Z", limit=10000), "bars"):
                for s, v in bars.items():
                    k, t = navn[s]; R += [(minut(b["t"])[1], k, t, b["c"], b["vw"], b["n"], b["h"], b["l"], b["v"]) for b in v]
        if not R: return 0
        np.savez_compressed(f, x=np.array(R, dtype=np.float32), naeste=kal[d]); return len(R)
    n = 0
    with ThreadPoolExecutor(4) as ex:
        for i, a in enumerate(ex.map(en, range(len(dage)))):
            n += a
            if i % 60 == 0: print("OH", U, dage[i], i + 1, "dage,", n, "minutkurser | sek.", round(time.time() - t0), flush=True)
    print("OH", U, "færdig", len([f for f in os.listdir("revxdata") if f.startswith(f"o_{U}_")]), "dage,", n, "minutkurser | sek.", round(time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
