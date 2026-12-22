"""Runde 7c: kan gevinsten i tynde aktier faktisk hentes? For et tilfældigt udsnit af handler (køb 1 ATR under åbning) måles minutkurser, bud/udbud og lukkeauktionen. Kun samlede tal vises. Kun 2016-23."""
import urllib.parse
from datetime import date

import numpy as np
from . import smaa_hent as H
from .dip import load
from .spil_hent import utc

B = "https://data.alpaca.markets/v2/stocks/"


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
    d, s, gr, luk = x
    b = hent(f"{s}/bars", timeframe="1Min", start=utc(d, 570), end=utc(d, 960), limit=1000).get("bars") or []
    if not b:
        return [np.nan] * 12
    t0 = b[0]["t"]
    mi = [int(q["t"][11:13]) * 60 + int(q["t"][14:16]) for q in b]
    off = int(utc(d, 570)[11:13]) * 60 + int(utc(d, 570)[14:16]) - 570
    mi = [m - off for m in mi]
    ram = [i for i, q in enumerate(b) if q["l"] < gr * .999]
    if not ram:
        return [np.nan] * 12
    i = ram[0]
    m = mi[i]
    kap = sum(q["v"] * q["vw"] for q in b[i:] if q["l"] < gr * .999)
    au = hent("auctions", symbols=s, start=str(date.fromordinal(d)), end=str(date.fromordinal(d))).get("auctions") or {}
    c = [q for z in au.get(s, []) for q in z.get("c") or []]
    ap, asz = (c[-1]["p"], sum(q.get("s", 0) for q in c if q["p"] == c[-1]["p"])) if c else (np.nan, 0)
    k = [foer(s, d, m), foer(s, d, 950), foer(s, d, 959)]
    return [m, kap, ap, asz * (ap if ap == ap else 0), *k[0], *k[1], *k[2], b[-1]["c"], len(b)]


def main():
    X, navne = load(3e4, 1.)
    gr = X["aab"] * (1 - X["atr"])
    z = np.flatnonzero(X["lav"] < gr * .999)
    y = np.array([date.fromordinal(int(q)).year for q in X["dag"][z]])
    rng = np.random.default_rng(3)
    med = lambda a: " ".join("%.2f" % q for q in np.nanpercentile(a, (25, 50, 75))) if np.isfinite(a).any() else "-"
    for ln, a, b in (("30-100t", 3e4, 1e5), ("100-300t", 1e5, 3e5), ("0,3-1 mio", 3e5, 1e6), ("1-3 mio", 1e6, 3e6), ("3-10 mio", 3e6, 1e7)):
        for an, a1, b1 in (("4-9%", .04, .09), (">9%", .09, 9)):
            for pn, y0, y1 in (("2016-20", 2016, 2020), ("2021-23", 2021, 2023)):
                q = z[(X["oms"][z] >= a) & (X["oms"][z] < b) & (X["atr"][z] >= a1) & (X["atr"][z] < b1) & (y >= y0) & (y <= y1)]
                q = rng.choice(q, 40, replace=False)
                J = [(int(X["dag"][i]), navne[int(X["nr"][i])], float(gr[i]), float(X["luk"][i])) for i in q]
                with H.ThreadPoolExecutor(8) as ex:
                    R = np.array(list(ex.map(maal, J)), float)
                g, luk = gr[q].astype(float), X["luk"][q].astype(float)
                sp = lambda i: 100 * (R[:, i + 1] - R[:, i]) / (R[:, i + 1] + R[:, i]) * 2
                pct = lambda v: 100 * (v / g - 1)
                m = lambda v: "%+.2f" % np.nanmean(v)
                print("MÅL oms %-9s ATR %-4s %s n %d | spread i %% ved køb %s; 15.50 %s; 15.59 %s | snit pr. handel: dagskurs-luk %s, lukkeauktion %s (n %d), bud 15.50 %s, midt 15.50 %s, bud 15.59 %s, midt 15.59 %s | auktion i USD %s | handlet under ordren USD %s | købsminut %s" % (
                    ln, an, pn, np.isfinite(R[:, 0]).sum(), med(sp(4)), med(sp(6)), med(sp(8)), m(pct(luk)), m(pct(R[:, 2])), np.isfinite(R[:, 2]).sum(), m(pct(R[:, 6])), m(pct((R[:, 6] + R[:, 7]) / 2)), m(pct(R[:, 8])), m(pct((R[:, 8] + R[:, 9]) / 2)), " ".join("%.0f" % v for v in np.nanpercentile(R[:, 3], (10, 25, 50))), " ".join("%.0f" % v for v in np.nanpercentile(R[:, 1], (10, 25, 50))), " ".join("%.0f" % v for v in np.nanpercentile(R[:, 0], (25, 50, 75)))), flush=True)


if __name__ == "__main__":
    main()
