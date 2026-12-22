"""Henter minutkurser for tyndt handlede aktier på de dage, hvor kursen faldt mindst 1 ATR under åbningen (kun de dage ville en fast købsordre blive handlet).
2024-26 hentes også, men vises ikke. Gemmes kun i Actions' interne cache."""
import os
import pickle
from collections import defaultdict
from datetime import date

import numpy as np

os.environ.setdefault("LAAST", "1")
from . import smaa_hent as H
from .dip import load
from .spil_hent import utc

K, OMS, ATR = 1.0, (3e4, 3e6), .04


def main():
    os.makedirs("tynddata", exist_ok=True)
    H.DIR = "tynddata"

    def udvalg():
        X, navne = load(3e4, 1.)
        z = np.flatnonzero((X["lav"] < X["aab"] * (1 - K * X["atr"]) * .999) & (X["oms"] >= OMS[0]) & (X["oms"] < OMS[1]) & (X["atr"] >= ATR))
        D = defaultdict(list)
        for i in z:
            D[int(X["dag"][i])].append((navne[int(X["nr"][i])], *(float(X[k][i]) for k in ("aab", "pc", "atr", "oms", "kurs", "luk", "lav", "r1", "r5", "r20", "gap", "trend"))))
        return dict(D)
    U = H.saved("udvalg", udvalg)
    print(len(U), "dage,", sum(map(len, U.values())), "aktiedage", flush=True)

    def en(d):
        L, B = U[d], defaultdict(list)
        s = [e[0] for e in L]
        for i in range(0, len(s), 60):
            q = dict(symbols=",".join(s[i:i + 60]), timeframe="1Min", start=utc(d, 570), end=utc(d, 959), limit=10000, adjustment="split", feed="sip")
            for bars in H.pages("https://data.alpaca.markets/v2/stocks/bars", q, "bars"):
                for n, r in bars.items():
                    B[n] += r
        off = int(utc(d, 570)[11:13]) * 60 + int(utc(d, 570)[14:16])
        ud = []
        for e in L:
            r = B.get(e[0], [])
            ud.append((np.array([int(b["t"][11:13]) * 60 + int(b["t"][14:16]) - off for b in r], np.int16), np.array([(b["o"], b["h"], b["l"], b["c"], b["v"]) for b in r], np.float32).reshape(-1, 5)))
        return d, ud

    for y in range(2016, 2027):
        def aar():
            with H.ThreadPoolExecutor(10) as ex:
                return dict(ex.map(en, [d for d in sorted(U) if date.fromordinal(d).year == y]))
        M = H.saved(f"minut{y}", aar)
        n = sum(len(v) for v in M.values())
        print(y, len(M), "dage,", n, "aktiedage, minutter pr. aktiedag i snit", round(sum(len(m) for v in M.values() for m, _ in v) / max(n, 1)), flush=True)


if __name__ == "__main__":
    main()
