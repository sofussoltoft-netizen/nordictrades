"""Måler det rigtige spread på et tilfældigt udsnit af "aktier i spil" (Alpacas historiske bud og udbud). Viser kun samlede tal."""
import pickle
import urllib.parse
from datetime import date

import numpy as np
from . import smaa_hent as H
from .spil_hent import utc

TID = {"9.36": 576, "10.00": 600, "11.30": 690, "15.55": 955}


def maal(x):
    d, e = x
    ud = []
    for m in TID.values():
        q = dict(start=utc(d, m), end=utc(d, m + 1), limit=1500, feed="sip")
        try:
            r = H.api(f"https://data.alpaca.markets/v2/stocks/{e[1]}/quotes?" + urllib.parse.urlencode(q)).get("quotes") or []
        except RuntimeError:
            r = []
        s = [(v["ap"] - v["bp"], (v["ap"] + v["bp"]) / 2) for v in r if v["ap"] > v["bp"] > 0]
        ud.append((np.median([a for a, _ in s]), np.median([b for _, b in s])) if len(s) > 5 else (np.nan, np.nan))
    return ud


def main():
    U = pickle.load(open("spildata/udvalg.pkl", "rb"))
    rng = np.random.default_rng(1)
    for navn, a, b in (("2016-20", 2016, 2020), ("2021-23", 2021, 2023)):
        ds = [d for d in U if a <= date.fromordinal(d).year <= b and U[d]]
        S = [(d, U[d][int(rng.integers(min(20, len(U[d]))))]) for d in rng.choice(ds, 130)]
        with H.ThreadPoolExecutor(8) as ex:
            R = np.array(list(ex.map(maal, S)))
        px, atr = np.array([e[2] for _, e in S]), np.array([e[4] for _, e in S])
        for i, t in enumerate(TID):
            ok = R[:, i, 0] > 0
            p, k = 100 * R[ok, i, 0] / R[ok, i, 1], 100 * R[ok, i, 0] / atr[ok]
            print("SPREAD", navn, "kl.", t, "n", ok.sum(), "| spread i %% af kursen: 25/50/75/90 %%-fraktil %s | i %% af ATR: %s | under 20 USD: %.3f%%, 20-60: %.3f%%, over 60: %.3f%%" % (
                " ".join("%.3f" % v for v in np.percentile(p, (25, 50, 75, 90))), " ".join("%.1f" % v for v in np.percentile(k, (25, 50, 75, 90))),
                *[np.median(p[(px[ok] >= lo) & (px[ok] < hi)]) for lo, hi in ((0, 20), (20, 60), (60, 1e9))]), flush=True)


if __name__ == "__main__":
    main()
