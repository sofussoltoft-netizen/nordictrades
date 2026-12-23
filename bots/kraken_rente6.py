"""Runde 45, del 6: skæve renter på Kraken med en rigtig modpart. Lang på Krakens future og kort på samme mønts future et andet sted (eller omvendt), så kun rente og prisforskel tæller. Modparten regnes med Binances future som stand-in for OKX' EU-futures: rigtig kurs hvert kvarter, rigtig rente og 0,2 % i gebyr og spread for begge dens handler.
Vælg på december 2025-juni 2026, lås juli-december. LAAST=1 åbner den låste del for KUN. Kun samlede tal skrives ud."""
import csv
import io
import itertools
import os
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import njit

from .fjern_boers import hent
from .kraken_rente3 import GEB, GR, N, SK, T0, laes

MODGEB = .2; A = "https://data.binance.vision/data/futures/um/"
MD = [f"{y}-{m:02d}" for y, m in [(2025, 12)] + [(2026, m) for m in range(1, 12)]]; DG = [f"2026-12-{d:02d}" for d in range(1, 22)]


def fil(sti):
    for k in range(4):
        try:
            with urllib.request.urlopen(A + sti, timeout=60) as r: z = zipfile.ZipFile(io.BytesIO(r.read())); return [x for x in csv.reader(io.TextIOWrapper(z.open(z.namelist()[0]))) if x and x[0][:1].isdigit()]
        except urllib.error.HTTPError as e:
            if e.code == 404: return []
            time.sleep(1 + k)
        except OSError: time.sleep(1 + k)
    return []


def modpart(m):
    """lukkekurs pr. kvarter, seneste kendte rente pr. time, rente betalt i kvarteret (%), eller None"""
    for s in (m + "USDT", "1000" + m + "USDT"):
        K = [x for f in [f"monthly/klines/{s}/15m/{s}-15m-{q}.zip" for q in MD] + [f"daily/klines/{s}/15m/{s}-15m-{q}.zip" for q in DG] for x in fil(f)]
        if K: break
    else: return None
    p = np.full(N, np.nan); i = np.array([(int(x[0]) // 1000 - T0) // SK for x in K]); v = np.array([float(x[4]) for x in K]); o = (i >= 0) & (i < N); p[i[o]] = v[o]
    F = [x for q in MD for x in fil(f"monthly/fundingRate/{s}/{s}-fundingRate-{q}.zip")]; b = np.zeros(N); kendt = np.zeros(N); L = sorted((int(x[0]) // 1000, float(x[1]) or 8., float(x[2]) * 100) for x in F)
    for t, timer, r in L:
        k = (t + 30 - T0) // SK - 1                       # betalt ved slutningen af kvarteret k
        if 0 <= k < N - 1: b[k + 1] += r; kendt[k + 1:] = r / timer
    return p, kendt, b


@njit(cache=True)
def handler(X, side, g, p0, p1, hmin, k1, spmax):
    """[ind, ud, Krakens afkast, modpartens, rente i alt, tvunget] i %. Positiv side: kort på Kraken, lang hos modparten"""
    ud = []; n = X.shape[1]; t = 1; bi, ai = (2, 3) if k1 else (0, 1)
    while t < n - 8:
        dag = t // 96
        if t % 96 > 72: t = (dag + 1) * 96 + 1; continue
        if X[5, t] * side < g: t += 1; continue
        b, a, i0 = X[bi, t], X[ai, t], X[4, t]
        if not (b > 0 and a > 0 and i0 > 0) or 100 * (a / b - 1) > spmax: t += 1; continue
        pin = b if side > 0 else a
        if side * (pin / i0 - 1) * 100 < p0: t += 1; continue
        slut = dag * 96 + 95; u = t + 4 * hmin; tv = 1.; w = -1
        while u <= slut:
            po = X[ai, u] if side > 0 else X[bi, u]
            if po > 0 and X[4, u] > 0:
                w = u
                if side * (po / X[4, u] - 1) * 100 <= p1: tv = 0.; break
            u += 1
        if w < 0: t = (dag + 1) * 96 + 1; continue
        u = w; po = X[ai, u] if side > 0 else X[bi, u]; r = 0.
        for q in range(t + 1, u + 1): r += side * X[6, q]
        ud.append((float(t), float(u), side * (1 - po / pin) * 100, side * (X[4, u] / i0 - 1) * 100, r, tv)); t = u + 1
    return ud


def main():
    t0 = time.time(); R = laes(); laast = os.environ.get("LAAST") == "1"; vende = (1782864000 - T0) // SK; okx = {x["instId"].split("-")[0] for x in hent("https://www.okx.com/api/v5/public/instruments?instType=FUTURES").get("data", []) if x.get("instCategory") in ("1", None, "") and int(x.get("expTime") or 0) / 1000 - time.time() > 400 * 86400}
    with ThreadPoolExecutor(24) as ex: M = dict(zip(R, ex.map(modpart, R)))
    D = {}
    for m, X in R.items():
        if M[m] is None: continue
        p, kendt, b = M[m]; mid = (X[0] + X[1]) / 2; sk = np.nanmedian(mid / p); f = 10. ** round(np.log10(sk)) if sk > 0 else 1.; p = p * f
        if not .9 < np.nanmedian(mid / p) < 1.1: print("KW springer over, anden mønt:", m, sk); continue
        Y = np.stack([X[0], X[1], X[2], X[3], p, X[5] - kendt, X[5] / 4 - b]); Y[:5, :vende if laast else 0] = np.nan; Y[:5, N if laast else vende:] = np.nan; D[m] = Y
    fork = {k: np.nanmedian([np.nanstd(np.log((Y[0] + Y[1]) / 2 / np.roll(Y[4], k))) for Y in D.values()]) * 100 for k in (-1, 0, 1)}
    print("KW", len(R), "futures,", len(D), "med modpart, heraf hos OKX", len(set(D) & okx), "| forskydning -1/0/+1 kvarter:", {k: round(float(v), 3) for k, v in fork.items()}, "| sek", round(time.time() - t0), flush=True)
    G = list(itertools.product((1, -1), (-99., 0., .02, .05, .1, .2), (.2, .5, 1., 2.), (-.3, 0., .2, .5), (0, 1, 4), (0, 1)))
    if os.environ.get("KUN"): G = [tuple(f(x) for f, x in zip((int, float, float, float, int, int), k.split(";"))) for k in os.environ["KUN"].split("|")]
    U = []; dage = ((N if laast else vende) - (vende if laast else (1765929600 - T0) // SK)) / 96
    for q in G:
        for hvem in ("alle", "OKX"):
            H = [(j, *h) for j, m in enumerate(D) if hvem == "alle" or m in okx for h in handler(D[m], *q[:5], bool(q[5]), 3.)]
            if len(H) < 30: continue
            A_ = np.array(H); v = A_[:, 3] + A_[:, 4] + A_[:, 5] - 2 * GEB - MODGEB; d = (A_[:, 1] // 96).astype(int); dm = np.array([v[d == x].mean() for x in np.unique(d)]); sv = np.sort(v)
            U.append((dm.mean() / dm.std() * len(dm)**.5, hvem, q, len(v), len(np.unique(A_[:, 0])), len(dm), v.mean(), np.median(v), 100 * (v > 0).mean(), sv[:-max(1, len(v) // 50)].mean(), v.min(), A_[:, 3].mean(), A_[:, 4].mean(), A_[:, 5].mean(), 100 * A_[:, 6].mean(), (A_[:, 2] - A_[:, 1]).mean() / 4, dm.sum() / dage * 30.4))
    print("KW", len(U), "udgaver, i plus pr. handel:", sum(u[6] > 0 for u in U), "| også uden de bedste 2 %:", sum(u[9] > 0 for u in U), flush=True)
    for navn, k in (("t", lambda u: -u[0]), ("sum", lambda u: -u[16])):
        for hvem in ("alle", "OKX"):
            for u in sorted((u for u in U if u[1] == hvem), key=k)[:14]: print("KW %-3s %-4s side %d renteforskel>%.2f ind>%.1f ud<%.1f mindst %d t %s | %d handler %d futures %d dage | %+.2f%% pr. handel, median %+.2f, plus %.0f%%, uden bedste 2%% %+.2f, værst %.1f | Kraken %+.2f modpart %+.2f rente %+.2f | tvunget %.0f%% holdt %.1f t | én ad gangen pr. dag %+.1f %%/md t %.1f" % (navn, u[1], *u[2][:5], "1.000$" if u[2][5] else "bedste", *u[3:6], *u[6:16], u[16], u[0]), flush=True)
    print("KW færdig", round(time.time() - t0))


if __name__ == "__main__":
    main()
