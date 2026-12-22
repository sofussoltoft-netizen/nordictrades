"""Runde 25: kan støjbåndet på Nasdaq gøres sikrere? Prøver tolv ting, man ved, før børsen åbner (VIX, gab, gårsdagen, ugedag ...). Valg 2016-20, tjek 2021-23; 2024-26 er allerede brugt og vises kun til sidst.
Ser også, om salg af optioner, der udløber samme dag, taber på andre dage end støjbåndet."""
import csv
import io
import os
import urllib.request
import warnings
from datetime import date

import numpy as np

from . import nasdaq as N
from .billig import load

warnings.simplefilter("ignore")


def cboe(navn):
    b = urllib.request.urlopen(urllib.request.Request(f"https://cdn.cboe.com/api/global/us_indices/daily_prices/{navn}_History.csv", headers={"User-Agent": "Mozilla/5.0"}), timeout=60).read().decode()
    ud = {}
    for r in csv.reader(io.StringIO(b)):
        if len(r) > 1 and r[0][:1].isdigit(): m, d, y = r[0].split("/"); ud[f"{y}-{int(m):02d}-{int(d):02d}"] = float(r[4] if len(r) > 4 else r[-1])
    return ud


def main():
    ds, a = load("etf", range(2016, 2027))["QQQ"]; D = [(str(date.fromordinal(int(d))), x) for d, x in zip(ds, a)]; U = [N.dagens(D, i) for i in range(91, len(D))]
    dg = np.array([u["dag"] for u in U]); g, h, s, aab, luk = (np.array([float(u[k]) for u in U]) for k in ("brutto", "handlet", "udsving", "aab", "luk")); r = (g - N.OMK * h) / s; n = len(dg)      # afkast i forhold til normalt udsving
    P = {"2016-20": dg < "2021", "2021-23": (dg >= "2021") & (dg < "2024"), "2024-26": dg >= "2024"}; sh = lambda x: x.mean() / x.std() * 252 ** .5 if len(x) > 20 else np.nan
    print("BF støjbånd alene, Sharpe", {p: round(sh(r[z]), 2) for p, z in P.items()}, "dage", n)
    X = {}; V = {}
    for k in ("VIX", "VIX9D", "VIX3M", "VVIX", "VXN", "SKEW"):
        try: V[k] = cboe(k); print("BF hentet", k, len(V[k]), max(V[k]))
        except Exception as e: print("BF mangler", k, repr(e)[:80])
    foer = lambda q: np.r_[np.nan, q[:-1]]; serie = lambda k: foer(np.array([V[k].get(d, np.nan) for d in dg]))                                                    # gårsdagens lukkekurs
    if "VIX" in V: v = serie("VIX"); X["VIX i går"] = v; X["VIX / udsving 14 dage"] = v / (s * 1587); X["VIX ændring i går"] = v / foer(v); X["VIX / 20 dages snit"] = v / np.array([np.nanmean(v[max(0, i - 20):i + 1]) for i in range(n)])
    if "VIX9D" in V: X["VIX9D / VIX"] = serie("VIX9D") / serie("VIX")
    if "VIX3M" in V: X["VIX / VIX3M"] = serie("VIX") / serie("VIX3M")
    if "VVIX" in V: X["VVIX"] = serie("VVIX")
    X["gab, størrelse"] = np.abs(aab / foer(luk) - 1) / s; X["gab"] = (aab / foer(luk) - 1) / s; X["gårsdagens bevægelse"] = np.abs(foer(luk) / foer(aab) - 1) / s; X["fem dages trend"] = np.r_[[np.nan] * 5, luk[4:-1] / luk[:-5] - 1] / s
    X["støjbånd i går"] = foer(r); X["støjbånd seneste 20 dage"] = np.array([r[max(0, i - 20):i].mean() if i >= 20 else np.nan for i in range(n)]); X["udsving 14 dage"] = s; X["ugedag"] = np.array([date.fromisoformat(d).weekday() for d in dg]) * 1.
    X["måned"] = np.array([int(d[5:7]) for d in dg]) * 1.
    for t, x in X.items():
        k = np.nanpercentile(x[P["2016-20"]], (33.3, 66.7)); q = np.where(np.isfinite(x), np.digitize(x, k), -1)
        print("BF %-26s" % t, "| Sharpe lav/mellem/høj:", " | ".join("%s %s" % (p, " ".join("%+.2f" % sh(r[z & (q == i)]) for i in range(3))) for p, z in P.items()), "| andel dage", " ".join("%.0f%%" % (100 * (q == i).mean()) for i in range(3)), flush=True)
    f = "revxdata/ops_SPXW.npz"
    if os.path.exists(f):
        from . import opt_sig as O
        p, risk = O.point("begge", "normal"); od = O.d; e = [O.E.index(m) for m in (210, 240, 270)]; b = [O.DD.index(x) for x in (.25, .5, .75)]; y = np.nanmean(p[:, e][:, :, b][..., 3, 0].reshape(len(od), -1), 1); iv = np.nanmean(O.EM[:, e, 0], 1); y = y / iv
        ix = {d: i for i, d in enumerate(dg)}; m = [(ix[d], i) for i, d in enumerate(od) if d in ix and np.isfinite(y[i]) and d < "2026"]; A = np.array([[r[i], y[j]] for i, j in m]); c = np.corrcoef(A.T)[0, 1]; A = A / A.std(0)
        print("BF optioner solgt kl. 13-14 og støjbånd, februar 2024-december 2025: dage", len(A), "sammenhæng %.2f" % c, "Sharpe støjbånd %.2f, optioner %.2f, begge lige meget %.2f" % (sh(A[:, 0]), sh(A[:, 1]), sh(A.mean(1))))


if __name__ == "__main__":
    main()
