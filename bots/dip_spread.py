"""Runde 7c: kan gevinsten i tynde aktier faktisk hentes? For et tilfældigt udsnit af handler (køb 1 ATR under åbning) måles minutkurser, bud/udbud og lukkeauktionen. Kun samlede tal vises. Kun 2016-23.
Alt regnes i aktiens kurs, som den var den dag (før senere aktiesplit)."""
import os
import urllib.parse
from datetime import date

import numpy as np
from . import smaa_hent as H
from .dip import load
from .spil_hent import utc

B = "https://data.alpaca.markets/v2/stocks/"
N = int(os.environ.get("N", 60))


def hent(url, **q):
    try:
        return H.api(B + url + "?" + urllib.parse.urlencode(dict(q, feed="sip")))
    except RuntimeError:
        return {}


def foer(s, d, m):
    """Sidste bud og udbud før minut m (minutter efter midnat i New York)."""
    r = hent(f"{s}/quotes", start=utc(d, max(m - 90, 570)), end=utc(d, m), limit=1, sort="desc").get("quotes") or []
    return (r[0]["bp"], r[0]["ap"]) if r and r[0]["ap"] > r[0]["bp"] > 0 else (np.nan, np.nan)


def maal(x):
    """[købsminut, handlet under ordren, auktion/ordre, auktionens beløb, bud og udbud kl. 15.50 og 15.59 / ordre, sidste handel/ordre, købskurs/ordre når ordren først ligger der kl. 9.32]"""
    d, s, gr = x
    tom = [np.nan] * 11
    b = hent(f"{s}/bars", timeframe="1Min", start=utc(d, 570), end=utc(d, 960), limit=1000).get("bars") or []
    if not b:
        return tom
    off = int(utc(d, 570)[11:13]) * 60 + int(utc(d, 570)[14:16]) - 570
    mi = [int(q["t"][11:13]) * 60 + int(q["t"][14:16]) - off for q in b]
    ram = [i for i, q in enumerate(b) if q["l"] < gr * .999]
    if not ram:
        return tom
    sen = [i for i in ram if mi[i] >= 572]
    kap = sum(q["v"] * q["vw"] for i, q in enumerate(b) if q["l"] < gr * .999 and mi[i] >= 572)
    au = hent("auctions", symbols=s, start=str(date.fromordinal(d)), end=str(date.fromordinal(d))).get("auctions") or {}
    c = [q for z in au.get(s, []) for q in z.get("c") or []]
    ap, asz = (c[-1]["p"], sum(q.get("s", 0) for q in c if q["p"] == c[-1]["p"])) if c else (np.nan, 0)
    k = [foer(s, d, 950), foer(s, d, 959)]
    return [mi[ram[0]], kap, ap / gr, asz * (ap if ap == ap else 0), k[0][0] / gr, k[0][1] / gr, k[1][0] / gr, k[1][1] / gr, b[-1]["c"] / gr, min(1., b[sen[0]]["o"] / gr) if sen else np.nan, mi[sen[0]] if sen else np.nan]


def main():
    X, navne = load(3e4, 1.)
    gr = X["aab"] * (1 - X["atr"])
    z = np.flatnonzero(X["lav"] < gr * .999)
    y = np.array([date.fromordinal(int(q)).year for q in X["dag"][z]])
    rng = np.random.default_rng(3)
    kv = lambda a, p=(25, 50, 75), f="%.2f": " ".join(f % q for q in np.nanpercentile(a, p)) if np.isfinite(a).any() else "-"

    def m(v):
        v = v[np.isfinite(v)]
        return "%+.2f (t %.1f, n %d)" % (v.mean(), v.mean() / max(v.std(), 1e-9) * len(v) ** .5, len(v)) if len(v) > 2 else "-"
    for ln, a, b in (("100-300t", 1e5, 3e5), ("0,3-1 mio", 3e5, 1e6)):
        for an, a1, b1 in (("4-9%", .04, .09), (">9%", .09, 9)):
            for pn, y0, y1 in (("2016-20", 2016, 2020), ("2021-23", 2021, 2023)):
                q = z[(X["oms"][z] >= a) & (X["oms"][z] < b) & (X["atr"][z] >= a1) & (X["atr"][z] < b1) & (y >= y0) & (y <= y1)]
                q = rng.choice(q, N, replace=False)
                J = [(int(X["dag"][i]), navne[int(X["nr"][i])], float(gr[i] * X["kurs"][i] / X["aab"][i])) for i in q]
                with H.ThreadPoolExecutor(8) as ex:
                    R = np.array(list(ex.map(maal, J)), float)
                luk = 100 * (X["luk"][q].astype(float) / gr[q] - 1)
                sp = lambda i: 200 * (R[:, i + 1] - R[:, i]) / (R[:, i + 1] + R[:, i])
                p = lambda v: 100 * (v - 1)
                slut = np.where(np.isfinite(R[:, 2]), R[:, 2], R[:, 8])
                print("MÅL oms %-9s ATR %-4s %s | spread i %% kl. 15.50 %s; 15.59 %s | snit pr. handel i %%: dagskurs %s; auktion %s; bud 15.50 %s; bud 15.59 %s; midt 15.59 %s | auktion i USD (10/25/50%%) %s | købt i første 2 min %.0f%%"
                      % (ln, an, pn, kv(sp(4)), kv(sp(6)), m(luk), m(p(R[:, 2])), m(p(R[:, 4])), m(p(R[:, 6])), m(p((R[:, 6] + R[:, 7]) / 2)), kv(R[:, 3], (10, 25, 50), "%.0f"), 100 * np.nanmean(R[:, 0] < 572)), flush=True)
                sen = np.isfinite(R[:, 9])
                print("MÅL    ordren ligger der først kl. 9.32: %d af %d handles stadig, købskurs i snit %.2f%% under ordren | gevinst til auktion %s; til bud 15.59 %s | handlet under ordren USD (10/25/50%%) %s | fordelt: dårligste/median/bedste %s"
                      % (sen.sum(), np.isfinite(R[:, 0]).sum(), 100 * np.nanmean(1 - R[:, 9]), m(100 * (slut / R[:, 9] - 1)), m(100 * (R[:, 6] / R[:, 9] - 1)), kv(R[sen, 1], (10, 25, 50), "%.0f"), kv(100 * (slut / R[:, 9] - 1), (5, 50, 95))), flush=True)


if __name__ == "__main__":
    main()
