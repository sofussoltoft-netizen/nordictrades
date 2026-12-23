"""Runde 45, del 4: skæve renter på Kraken, handlet tålmodigt. Går kun ind, når renten har været høj i flere timer, og når prisen, man faktisk kan få, ikke ligger dårligere end indekset. Går ud, når man kan købe tilbage tæt på indekset, eller sent på dagen.
Vælg på december 2025-juni 2026, lås juli-december. LAAST=1 åbner den låste del for KUN=\"side;g;L;p0;p1;hmin;k1\". Kun samlede tal skrives ud."""
import itertools
import os
import time

import numpy as np
from numba import njit

from . import revolutx as rx
from .fjern_boers import hent
from .kraken_rente3 import GEB, GR, SK, T0, laes


@njit(cache=True)
def handler(X, side, g, L, p0, p1, hmin, k1, spmax):
    """[ind, ud, futurens afkast, indeksets, rente, tvunget ud] i %"""
    ud = []; n = X.shape[1]; t = 4 * L + 1; bi, ai = (2, 3) if k1 else (0, 1)
    while t < n - 8:
        dag = t // 96
        if t % 96 > 60: t = (dag + 1) * 96 + 1; continue
        m = 0.
        for q in range(L): m += X[5, t - 4 * q] * side
        if X[5, t] * side < g or m / L < g: t += 4; continue
        b, a, i0 = X[bi, t], X[ai, t], X[4, t]
        if not (b > 0 and a > 0 and i0 > 0) or 100 * (a / b - 1) > spmax: t += 4; continue
        pin = b if side > 0 else a
        if side * (pin / i0 - 1) * 100 < p0: t += 4; continue
        slut = dag * 96 + 95; u = t + 4 * hmin; tv = 1.; w = -1
        while u <= slut:
            po = X[ai, u] if side > 0 else X[bi, u]
            if po > 0 and X[4, u] > 0:
                w = u
                if side * (po / X[4, u] - 1) * 100 <= p1: tv = 0.; break
            u += 1
        if w < 0: t = (dag + 1) * 96 + 1; continue
        u = w; po = X[ai, u] if side > 0 else X[bi, u]; r = 0.
        for q in range(t, u): r += side * X[5, q] / 4
        ud.append((float(t), float(u), side * (1 - po / pin) * 100, side * (X[4, u] / i0 - 1) * 100, r, tv)); t = (u // 4 + 1) * 4 + 1
    return ud


def tal(A, omk):
    v = A[:, 2] + A[:, 3] + A[:, 4] - 2 * GEB - omk; d = (A[:, 0] // 96).astype(int); m = np.array([v[d == q].mean() for q in np.unique(d)]); return v, m


def main():
    t0 = time.time(); R = laes(); laast = os.environ.get("LAAST") == "1"; vende = (1782864000 - T0) // SK
    rev = {p.split("/")[0] for p in rx.revolut("/configuration/pairs")}; okx = {x["instId"].split("-")[0] for x in hent("https://www.okx.com/api/v5/public/instruments?instType=FUTURES").get("data", []) if x.get("instCategory") in ("1", None, "") and int(x.get("expTime") or 0) / 1000 - time.time() > 400 * 86400}
    print("KT", len(R), "futures; også på Revolut X:", len(rev & set(R)), "; på OKX:", len(okx & set(R)), "sek", round(time.time() - t0), flush=True)
    for X in R.values(): X[:, :vende if laast else 0] = np.nan; X[5, :vende if laast else 0] = 0; X[:5, len(GR) if laast else vende:] = np.nan
    G = [(s, g, L, p0, p1, h, k) for s, g, L, p0, p1, h, k in itertools.product((1, -1), (.03, .06, .12, .25), (1, 6), (-9., -.3, 0., .3), (-.2, 0., .2, .5), (1, 6, 12), (0, 1))]
    if os.environ.get("KUN"): G = [tuple(f(x) for f, x in zip((int, float, int, float, float, int, int), k.split(";"))) for k in os.environ["KUN"].split("|")]
    U = []
    for q in G:
        for hvem, omk in (("alle", .1), ("med modpart", .1)):
            S = [m for m in R if hvem == "alle" or m in (rev if q[0] > 0 else okx)]; H = [h for m in S for h in handler(R[m], *q[:6], bool(q[6]), 2.)]; nm = sum(1 for m in S if len(handler(R[m], *q[:6], bool(q[6]), 2.)))
            if len(H) < 40: continue
            A = np.array(H); v, m = tal(A, omk); U.append((m.mean() / m.std() * len(m)**.5, hvem, q, len(v), nm, len(m), v.mean(), np.median(v), 100 * (v > 0).mean(), A[:, 2].mean(), A[:, 3].mean(), A[:, 4].mean(), 100 * A[:, 5].mean(), (A[:, 1] - A[:, 0]).mean() / 4, np.sort(v)[:-max(1, len(v) // 100)].mean(), A[:, 2].mean() + A[:, 4].mean() - 2 * GEB, m.mean(), m.min()))
    print("KT", len(U), "udgaver, i plus:", sum(u[6] > 0 for u in U), "| snit pr. dag i plus:", sum(u[16] > 0 for u in U), flush=True)
    for navn, k in (("bedst t", lambda u: -u[0]), ("bedst snit", lambda u: -u[6])):
        for hvem in ("alle", "med modpart"):
            for u in sorted((u for u in U if u[1] == hvem), key=k)[:12]: print("KT %-10s %-11s side %d rente>%.2f snit %d t, ind>%.1f ud<%.1f, mindst %d t, %s | %d handler, %d futures, %d dage | %+.3f%% pr. handel (median %+.2f, plus %.0f%%, uden bedste 1%% %+.2f), futuren %+.2f indeks %+.2f rente %+.2f, tvunget %.0f%%, holdt %.1f t | pr. dag %+.3f t %.1f værst %.1f | uden modpart %+.2f" % (navn, u[1], *u[2][:6], "1.000$" if u[2][6] else "bedste", *u[3:9], u[14], *u[9:14], u[16], u[0], u[17], u[15]), flush=True)
    print("KT færdig", round(time.time() - t0))


if __name__ == "__main__":
    main()
