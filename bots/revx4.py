"""Runde 13, del 5: faste bud på Revolut X med styring af risikoen. Hvert par har sin del af pengene. Buddet ligger en vis andel af det sædvanlige halve spread under midten,
aldrig tættere på end dmin og længere væk, når kursen svinger. Står det forrest i køen, handles det, når nogen sælger billigere. Beholdningen sælges med et fast salgsbud over midten,
efter en frist til midten og til sidst til markedspris. Kun det, man vidste L sekunder før, bruges."""
import itertools
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import numba as nb
import numpy as np
from .revx2 import S, fair

TAKER = .0009
MAPPE = "revxdata"
DT = 10


@nb.njit(cache=True)
def dag(t, p, q, sg, M, hs, sv, L, c1, dmin, kv, c2, T, stop, kapital, foran, start):
    """M: midten (pr. sekund), hs: sædvanligt halvt spread, sv: udsving over 10 minutter. foran=1: buddet ligger lige foran det, den anden handlede til.
    Giver (afkast, handler, omsætning/kapital, tvangssalg, tid med beholdning, dybeste punkt, gevinst fra faste salg)."""
    cash, inv, ind, kost, n, oms, tv, tid, dyb, i, N = kapital, 0., 0., 0., 0, 0., 0, 0., 0., 0, len(t)
    for g in range(start, S - 60, DT):
        k = g - L
        m, h, s = M[k], hs[k], sv[k]
        d1 = max(dmin, c1 * h, kv * s)
        d2 = max(c2 * h, .0002)
        if inv > 0:
            alder = g - ind
            ud = alder > T or g >= S - 60 - DT or (stop > 0 and M[g] < kost * (1 - stop))
            if ud:
                x = M[g] * (1 - max(hs[g], .0002) - TAKER)
                cash += inv * x; oms += inv * x; inv = 0.; tv += 1
            elif alder > T * .5:
                d2 = .0
            tid += DT
        while i < N and t[i] < g:
            i += 1
        while i < N and t[i] < g + DT:
            if sg[i] < 0:
                b = m * (1 - d1)
                if h > 0 and cash > kapital * .05 and p[i] < b * (1 - 2e-5) and g < S - 3600:
                    if foran:
                        b = p[i] * (1 + 2e-5)
                    v = min(cash / b, q[i])
                    kost = (kost * inv + v * b) / (inv + v)
                    if inv <= 0:
                        ind = g
                    cash -= v * b; oms += v * b; n += 1; inv += v
            elif inv > 0:
                a = m * (1 + d2)
                if p[i] > a * (1 + 2e-5):
                    if foran:
                        a = p[i] * (1 - 2e-5)
                    v = min(inv, q[i])
                    cash += v * a; oms += v * a; n += 1; inv -= v
                    if inv * a < kapital * .002:
                        cash += inv * a * (1 - h - TAKER); inv = 0.
            i += 1
        dyb = min(dyb, cash + inv * M[g] - kapital)
    return cash / kapital - 1, n, oms / kapital, tv, tid / S, dyb / kapital


def basis(D, B, q):
    """USDT mod dollar/euro ud fra alle pars handler den foregående time, midt mellem køb og salg."""
    x = np.array(sorted((t, p / fair(D, B, s)[int(t)], g) for s in D if s.endswith("/" + q) for t, p, _, g in D[s]))
    x = x[np.isfinite(x[:, 1]) & (np.abs(x[:, 1] - 1) < .03)]
    ud = np.ones(S)
    for h in range(300, S + 1, 300):
        a, b = np.searchsorted(x[:, 0], (h - 3600, h))
        z = x[a:b]; kb, sl = z[z[:, 2] > 0, 1], z[z[:, 2] < 0, 1]
        v = (np.median(kb) + np.median(sl)) / 2 if len(kb) >= 10 and len(sl) >= 10 else ud[h - 1]
        ud[h:h + 300] = v
        if h == 300:
            ud[:300] = v
    return ud


def eget(x, F):
    """(skævhed mod Binance, halvt spread) for parret de foregående tre timer; 0, når der er for få handler."""
    lo, hs = np.zeros(S), np.zeros(S); k = x[:, 0].astype(int); r = x[:, 1] / F[k] - 1
    kb, sl = x[:, 3] > 0, x[:, 3] < 0
    tk, rk, ts, rs = x[kb, 0], r[kb], x[sl, 0], r[sl]
    for h in range(600, S, 300):
        a, b = np.searchsorted(tk, (h - 10800, h)); c, d = np.searchsorted(ts, (h - 10800, h))
        if b - a >= 5 and d - c >= 5:
            u, v = np.median(rk[a:b]), np.median(rs[c:d])
            lo[h:h + 300] = np.clip((u + v) / 2, -.01, .01); hs[h:h + 300] = np.clip((u - v) / 2, 0, .02)
    return lo, hs


def udsving(F):
    """Typisk bevægelse på 10 minutter, målt på minutkurser de seneste 30 minutter."""
    m = F[59::60]; r = np.r_[0, np.diff(np.log(m))] ** 2
    c = np.cumsum(r); w = np.r_[c[:30], c[30:] - c[:-30]] / np.minimum(np.arange(1, len(r) + 1), 30)
    v = np.sqrt(w * 10)
    return np.r_[np.zeros(60), np.repeat(v, 60)][:S]


def samlet(x):
    """Handler på samme tidspunkt og side er én ordre, der åd sig gennem bogen: kun den første og bedste kurs tæller, når vi ligger lige foran."""
    ud = []
    for t, p, q, g in x:
        if ud and t - ud[-1][0] < .02 and g == ud[-1][3]:
            ud[-1][1] = max(ud[-1][1], p) if g < 0 else min(ud[-1][1], p)
            ud[-1][2] += q
        else:
            ud.append([t, p, q, g])
    return np.array(ud)


def hent(d):
    D, B = pickle.load(open(f"{MAPPE}/{d}.pkl", "rb")), pickle.load(open(f"{MAPPE}/b{d}.pkl", "rb"))
    ba, ud = {q: basis(D, B, q) for q in ("USD", "EUR")}, []
    for s, x in D.items():
        if len(x) < 20:
            continue
        F = fair(D, B, s) * ba[s.split("/")[1]]
        if not np.isfinite(F).any():
            continue
        F = np.where(np.isfinite(F), F, F[np.isfinite(F)][0])
        lo, hs = eget(x, F)
        ud.append((s, x, F * (1 + lo), hs, udsving(F)))
    return ud


GITTER = [dict(L=L, c1=c1, dmin=dm, kv=kv, c2=c2, T=T, stop=st, kapital=ka, foran=fo) for L, c1, dm, kv, c2, T, st, ka, fo in
          itertools.product((5, 20), (.5, .75, .95), (.001, .002), (0., .5, 1.), (.3, .7), (1800, 7200, 28800), (0., .03), (10., 50.), (0, 1))]


def en(d):
    ud = {}
    for s, x, M, hs, sv in hent(d):
        z = samlet(x)
        ud[s] = (float(np.median(hs[hs > 0])) if (hs > 0).any() else 0., len(x), float(np.median(sv)),
                 np.array([dag(*(z if g["foran"] else x).T.copy(), M, hs, sv, start=10800, **g) for g in GITTER], np.float32))
    return d, ud


def main():
    dage = sorted(x[:-4] for x in os.listdir(MAPPE) if x[0] == "2")
    if os.environ.get("TIL"):
        dage = [d for d in dage if d <= os.environ["TIL"]]
    with ProcessPoolExecutor() as ex:
        R = dict(ex.map(en, dage))
    pickle.dump((GITTER, R), open(f"{MAPPE}/mm.pkl", "wb"))
    print(len(dage), "dage,", len({s for r in R.values() for s in r}), "par,", len(GITTER), "indstillinger", flush=True)
    A = np.array([np.mean([v[3][:, 0] for v in R[d].values()], 0) for d in dage])
    vis = lambda g: " ".join(f"{k}={v}" for k, v in g.items())
    for fo in (0, 1):
        ix = [i for i, g in enumerate(GITTER) if g["foran"] == fo]
        print("MM", "lige foran" if fo else "fast afstand", "| snit af alle indstillinger %+.2f%%/dag, andel i plus %.0f%%" % (100 * A[:, ix].mean(), 100 * (A[:, ix].mean(0) > 0).mean()))
        for j in sorted(ix, key=lambda i: -A[:, i].mean())[:8]:
            print("MM   ", vis(GITTER[j]), "| afkast/dag %+.2f%% | dage: %s" % (100 * A[:, j].mean(), " ".join("%+.2f" % (100 * x) for x in A[:, j])))
        for k in ("L", "c1", "dmin", "kv", "c2", "T", "stop", "kapital"):
            print("MM    efter", k, {v: "%+.2f%%" % (100 * A[:, [i for i in ix if GITTER[i][k] == v]].mean()) for v in sorted({g[k] for g in GITTER})})


if __name__ == "__main__":
    main()
