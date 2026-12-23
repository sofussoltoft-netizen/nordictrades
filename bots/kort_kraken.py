"""Runde 42, del 4: kort på Krakens og OKX' europæiske futures en time efter, at Binance har meldt, at en mønt fjernes eller får overvågningsmærke. Rigtige handler og mærkekurs pr. minut, og den rente, korte positioner har betalt.
kort_liste.txt: tidspunkt, mønt, type (offentlige meldinger). Kun samlede tal og afkast skrives ud."""
import os
import time
from collections import defaultdict

import numpy as np
from .fjern_boers import hent

D, H = (300, 900, 3600), (14400, 28800, 86400)


def lys(slags, m, fra, til):
    ud = {}
    while fra < til:
        d = hent(f"https://futures.kraken.com/api/charts/v1/{slags}/PF_{m}USD/1m?from={fra}&to={til}"); c = d.get("candles") or []; time.sleep(.12)
        for x in c: ud[x["time"] // 1000] = [float(x[k]) for k in ("open", "high", "low", "close", "volume")]
        if not d.get("more_candles") or not c: break
        fra = max(ud) + 60
    return np.array([[k, *v] for k, v in sorted(ud.items())])


def okx_lys(inst, fra, til):
    ud, a = {}, til * 1000
    for _ in range(30):
        c = hent(f"https://www.okx.com/api/v5/market/history-candles?instId={inst}&bar=1m&limit=100&after={a}").get("data") or []; time.sleep(.11)
        for x in c: ud[int(x[0]) // 1000] = [*map(float, x[1:5]), float(x[7] or 0)]
        if not c or int(c[-1][0]) < fra * 1000: break
        a = int(c[-1][0])
    return np.array([[k, *v] for k, v in sorted(ud.items()) if k >= fra])


def maal(t, a, mk):
    """afkast ved kort: ind til første handel efter T+d, ud til sidste handel før T+d+h (højst kl. 23.50 UTC). Er der ingen handel inden for 30 min., bruges mærkekursen."""
    til = lambda q: min(q, t - t % 86400 + 85800); f = lambda b, q: (b[b[:, 0] <= q - 60][-1:, 4] if len(b) and (b[:, 0] <= q - 60).any() else [np.nan])[0]; h_ = a[a[:, 5] > 0] if len(a) else a; ud = []
    for d in D:
        s = h_[(h_[:, 0] >= t + d) & (h_[:, 0] < t + d + 1800)] if len(h_) else h_; ind = s[0, 1] if len(s) else f(mk, t + d)
        for h in H:
            q = til(t + d + h); z = h_[(h_[:, 0] > t + d) & (h_[:, 0] <= q - 60) & (h_[:, 0] > q - 1800)] if len(h_) else h_; ud.append(100 * (1 - (z[-1, 4] if len(z) else f(mk, q)) / ind) if q > t + d + 1800 else np.nan)
    return ud


def main():
    t0 = time.time(); E = [(int(a), b, c) for a, b, c in (l.split() for l in open(os.path.join(os.path.dirname(__file__), "kort_liste.txt"))) if int(os.environ.get("FRA", 1704067200)) < int(a) < int(os.environ.get("TIL", 9e9))]; O = {x["instId"].split("-")[0]: x["instId"] for x in hent("https://www.okx.com/api/v5/public/instruments?instType=FUTURES").get("data", []) if x.get("instCategory") in ("1", None, "") and int(x.get("expTime") or 0) / 1000 - time.time() > 400 * 86400}; R = []
    for t, m, ty in E:
        for boers in ("kraken", "okx"):
            fra, til = t - 3600, t - t % 86400 + 86400
            if boers == "kraken": a = lys("trade", m, fra, til); mk = lys("mark", m, fra, til) if len(a) else a
            else: a = okx_lys(O[m], fra, til) if m in O and t > 1776200000 else np.zeros((0, 6)); mk = a
            if len(a) < 2 or not (a[:, 0] < t + 3600).any(): continue
            r = maal(t, a, mk); fr = 0.
            if boers == "kraken":
                F = hent(f"https://futures.kraken.com/derivatives/api/v4/historicalfundingrates?symbol=PF_{m}USD").get("rates") or []; from_ = time.strftime("%Y-%m-%dT%H", time.gmtime(t + 3600)); to_ = time.strftime("%Y-%m-%dT%H", time.gmtime(min(t + 3600 + 28800, til))); fr = 100 * sum(float(x.get("relativeFundingRate") or 0) for x in F if from_ < x["timestamp"][:13] <= to_) if F else np.nan; time.sleep(.2)
            v = a[(a[:, 0] >= t) & (a[:, 0] < t + 9 * 3600) & (a[:, 5] > 0)]; oms = (v[:, 5] * (v[:, 4] if boers == "kraken" else 1)).sum(); R.append((t, m, ty, boers, r, fr, len(v), oms))
            print("KK", time.strftime("%F %H:%M", time.gmtime(t)), boers, ty, m, "| kort fra 5 min 4t/8t/dag %+.1f/%+.1f/%+.1f | 15 min %+.1f/%+.1f/%+.1f | 1 time %+.1f/%+.1f/%+.1f" % tuple(r), "| rente 8 t (plus = vi får) %+.2f%% | minutter med handel %d, handlet %.0f tusind" % (fr, len(v), oms / 1e3), flush=True)
    for boers in ("kraken", "okx", "begge"):
        for ty in ("mærke", "fjernes", "alle"):
            g = defaultdict(list)
            for x in R:
                if (boers == "begge" or x[3] == boers) and (ty == "alle" or x[2] == ty): g[x[0]].append(x)
            if not g: continue
            T = sorted(g); M = np.array([np.nanmean([x[4] for x in g[t]], 0) for t in T]); fr = np.array([np.nanmean([x[5] for x in g[t]]) if np.isfinite([x[5] for x in g[t]]).any() else 0 for t in T]); y = np.array([time.gmtime(t).tm_year for t in T]); print("KK SAMLET", boers, ty, sum(map(len, g.values())), "mønter i", len(T), "meldinger | rente i snit %+.2f%%" % fr.mean())
            for k, (d, h) in enumerate((d, h) for d in D for h in H): a = M[:, k]; o = np.isfinite(a); a, z = a[o], y[o]; print("KK    ind efter %4d s, holdt %5d s: %+.2f%% pr. melding (median %+.2f, plus %d af %d, værste %+.1f, t %.1f) | %s" % (d, h, a.mean(), np.median(a), (a > 0).sum(), len(a), a.min(), a.mean() / a.std() * len(a)**.5, " ".join("%d: %+.1f (%d)" % (q, a[z == q].mean(), (z == q).sum()) for q in np.unique(z))), flush=True)
    print("KK færdig", round(time.time() - t0))


if __name__ == "__main__":
    main()
