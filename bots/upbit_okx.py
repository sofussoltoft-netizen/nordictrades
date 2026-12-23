"""Runde 51, del 10: kan Upbit-reglen også handles på OKX' europæiske futures (X-Perps, åbnede 30. marts 2026)? Ind- og udgang til de priser, andre faktisk handlede til i samme retning lige efter. Kun afkast i procent."""
import os
import pickle
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .fjern_boers import hent
from .korea_bog import FIL
from .korea_bog_an import handel

O = "https://www.okx.com/api/v5/"


def vindue(i, a, b, maks=25):
    """alle handler i [a, b) sekunder: (sek, pris, antal, side)"""
    ud, efter = [], int(b * 1000)
    for _ in range(maks):
        d = hent(f"{O}market/history-trades?instId={i}&type=2&after={efter}&limit=100").get("data") or []; time.sleep(.25)
        if not d: break
        ud += [(int(x["ts"]) / 1000, float(x["px"]), float(x["sz"]), 1 if x["side"] == "buy" else -1) for x in d]; efter = int(d[-1]["ts"])
        if efter < a * 1000: break
    return np.array([u for u in ud if a <= u[0] < b], float).reshape(-1, 4)


def pris(i, t, side):
    """snitpris for andres handler i vores retning, først inden for 5 min, ellers 30"""
    for d in (300, 1800):
        h = vindue(i, t, t + d); q = h[h[:, 3] == side] if len(h) else h
        if len(q): return (q[:, 1] * q[:, 2]).sum() / q[:, 2].sum(), d, h[:, 1].mean()
    return None


def main():
    I = {x["instId"].split("-")[0]: (x["instId"], int(x["listTime"]) / 1000) for x in hent(f"{O}public/instruments?instType=FUTURES").get("data", []) if "XPERP" in x["instId"]}
    E, sidst = [], {}
    for l in open(os.path.join(os.path.dirname(__file__), "korea_liste.txt")):
        t, m, ty = l.split(); t = int(t)
        if ty.startswith("noteres") and ty.endswith("upbit") and t > 1774800000:
            if t - sidst.get(m, 0) >= 86400: E.append((t, m, ty))
            sidst[m] = t
    K = {}
    for x in pickle.load(open(FIL, "rb")):
        if x[2].startswith("noteres") and x[2].endswith("upbit"): v = handel(x, stop=30); K[x[0], x[1]] = v
    V = [e for e in E if e[1] in I and I[e[1]][1] < e[0]]; print("KO Upbit-noteringer siden 30. marts 2026:", len(E), "| havde en future hos OKX da:", len(V), "| kunne handles på Kraken:", sum(K.get(e[:2]) is not None for e in E), flush=True)

    def en(e):
        t, m, ty = e; i = I[m][0]; slut = t - t % 86400 + 85800; ud = min(t + 32400, slut); a = pris(i, t + 3600, -1); b = pris(i, ud, 1)
        if ud < t + 7200 or not a or not b: return e, None
        n = f"{O}public/funding-rate-history?instId={i}&before={int((t + 3600) * 1000)}&after={int(ud * 1000)}&limit=100"; F = hent(n).get("data") or []; r = sum(float(x["realizedRate"]) for x in F)
        return e, (100 * (1 - b[0] / a[0]) - .1 + 100 * r, a[1], b[1], 100 * r)
    with ThreadPoolExecutor(3) as ex: R = list(ex.map(en, V))
    g, x, alle = {}, {}, {}
    for (t, m, ty), v in R:
        k = K.get((t, m)); print("KP", time.strftime("%F %H:%M", time.gmtime(t)), m, "OKX", "ingen handler" if v is None else "%+.1f%% (rente %+.2f, handler inden for %d/%d min)" % (v[0], v[3], v[1] // 60, v[2] // 60), "| Kraken", "-" if k is None else "%+.1f%%" % k)
        if v is not None: g.setdefault(t // 1800, []).append(v[0]); (x.setdefault(t // 1800, []).append(v[0]) if k is None else None)
        alle.setdefault(t // 1800, []).append(k if k is not None else (v[0] if v is not None else np.nan))
    for navn, d in (("alle på OKX", g), ("kun dem, Kraken ikke har", x), ("Kraken, ellers OKX", alle)):
        a = np.array([np.nanmean(v) for v in d.values()]); a = a[np.isfinite(a)]
        if len(a) > 2: k = np.cumprod(1 + a / 100); print("KO %-26s n %d snit %+.2f%% median %+.2f plus %d t %.1f værst %+.1f | 1.000 kr -> %.0f på %.1f mdr." % (navn, len(a), a.mean(), np.median(a), (a > 0).sum(), a.mean() / a.std(ddof=1) * len(a)**.5, a.min(), 1000 * k[-1], (1798000000 - 1774800000) / 2629800))


if __name__ == "__main__":
    main()
