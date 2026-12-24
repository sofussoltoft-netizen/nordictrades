"""Runde 13, del 7: én lille konto med faste bud på mange par ad gangen på Revolut X.
Pengene deles mellem de par, der har et bredt nok spread lige nu, og hvert par må højst få en fast andel. Et bud handles kun, når nogen faktisk solgte billigere, eller når kursen på Binance
er faldet så meget, at andre ville udnytte vores gamle bud. Alt er solgt inden midnat. Valg: januar-juni, tjek: juli-september, låst: oktober-december."""
import itertools
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor

import numba as nb
import numpy as np
from .revx2 import S, fair
from .revx4 import DT, MAPPE, basis, samlet, udsving

ARB = .0005


@nb.njit(cache=True)
def konto(t, w, p, q, sg, M, H, V, L, hmin, c1, dmin, kv, c2, T, andel, K, foran, taker, maker, start):
    """t,w,p,q,sg: alle handler i tidsorden (w = parnummer). M, H, V: midte, sædvanligt halvt spread og udsving, par x sekund.
    Giver (afkast, handler, omsætning/kapital, tvangssalg, snit af andel i mønter, dybeste punkt)."""
    P, N = M.shape[0], len(t)
    inv, ind, bid, ask, rest = np.zeros(P), np.zeros(P), np.zeros(P), np.zeros(P), np.zeros(P)
    cash, n, oms, tv, tid, dyb, i, trin = K, 0, 0., 0, 0., 0., 0, 0
    while i < N and t[i] < start:
        i += 1
    for g in range(start, S - 60, DT):
        k, aktive, slut = g - L, 0, g >= S - 60 - DT
        for j in range(P):
            m, h = M[j, k], H[j, k]
            bid[j] = ask[j] = rest[j] = 0.
            if inv[j] > 0:
                alder = g - ind[j]
                if alder > T or slut:
                    x = M[j, g] * (1 - max(H[j, g], .0005) - taker)
                    cash += inv[j] * x; oms += inv[j] * x; inv[j] = 0.; tv += 1
                else:
                    ask[j] = m * (1 + (max(c2 * h, .0002) if alder < T * .5 else 0.))
            if h >= hmin and h > 0 and g < S - 3600 and inv[j] * m < andel * K * .8:
                bid[j] = m * (1 - max(dmin, c1 * h, kv * V[j, k])); aktive += 1
        if aktive:
            for j in range(P):
                if bid[j] > 0:
                    rest[j] = min(cash / aktive, andel * K - inv[j] * bid[j])
        for sek in range(g, g + DT):
            for j in range(P):
                if rest[j] > 0 and bid[j] > M[j, sek] * (1 + ARB):
                    v = rest[j] / bid[j]
                    if inv[j] <= 0:
                        ind[j] = g
                    inv[j] += v; cash -= rest[j] * (1 + maker); oms += rest[j]; rest[j] = 0.; n += 1
                if inv[j] > 0 and ask[j] > 0 and ask[j] < M[j, sek] * (1 - ARB):
                    cash += inv[j] * ask[j] * (1 - maker); oms += inv[j] * ask[j]; inv[j] = 0.; n += 1
            while i < N and t[i] < sek + 1:
                j = w[i]
                if sg[i] < 0:
                    if rest[j] > 0 and p[i] < bid[j] * (1 - 2e-5):
                        b = p[i] * (1 + 2e-5) if foran else bid[j]
                        v = min(rest[j] / b, q[i])
                        if inv[j] <= 0:
                            ind[j] = g
                        inv[j] += v; cash -= v * b * (1 + maker); oms += v * b; rest[j] -= v * b; n += 1
                        if rest[j] < K * 1e-4:
                            rest[j] = 0.
                elif inv[j] > 0 and ask[j] > 0 and p[i] > ask[j] * (1 + 2e-5):
                    a = p[i] * (1 - 2e-5) if foran else ask[j]
                    v = min(inv[j], q[i])
                    inv[j] -= v; cash += v * a * (1 - maker); oms += v * a; n += 1
                    if inv[j] * a < K * 2e-4:
                        cash += inv[j] * a * (1 - H[j, g] - taker); inv[j] = 0.
                i += 1
        if g % 60 == 0:
            e = cash
            for j in range(P):
                e += inv[j] * M[j, g]
            dyb = min(dyb, e / K - 1); tid += 1 - cash / e; trin += 1
    return cash / K - 1, n, oms / K, tv, tid / max(trin, 1), dyb


def eget(x, F):
    """(skævhed mod Binance, halvt spread) de foregående tre timer. Spread 0 = intet bud: for få handler, eller parret handles over 1 % skævt."""
    lo, hs = np.zeros(S), np.zeros(S); k = x[:, 0].astype(int); r = x[:, 1] / F[k] - 1
    kb, sl = x[:, 3] > 0, x[:, 3] < 0
    tk, rk, ts, rs = x[kb, 0], r[kb], x[sl, 0], r[sl]
    for h in range(600, S, 300):
        a, b = np.searchsorted(tk, (h - 10800, h)); c, d = np.searchsorted(ts, (h - 10800, h))
        if b - a >= 5 and d - c >= 5:
            u, v = np.median(rk[a:b]), np.median(rs[c:d])
            if abs(u + v) / 2 < .01 and u - v < .04:
                lo[h:h + 300] = (u + v) / 2; hs[h:h + 300] = max((u - v) / 2, 0)
    return lo, hs


def hent(d, valuta=("USD", "EUR")):
    D, B = pickle.load(open(f"{MAPPE}/{d}.pkl", "rb")), pickle.load(open(f"{MAPPE}/b{d}.pkl", "rb"))
    ba, navne, M, H, V, X = {q: basis(D, B, q) for q in ("USD", "EUR")}, [], [], [], [], []
    for s, x in D.items():
        q = s.split("/")[1]
        if len(x) < 20 or q not in valuta:
            continue
        F = fair(D, B, s) * ba[q]
        ok = np.isfinite(F)
        if ok.mean() < .9:
            continue
        F = np.where(ok, F, F[ok][0]); lo, hs = eget(x, F); z = samlet(x)
        X.append(np.c_[z, np.full(len(z), len(navne))]); navne.append(s)
        M.append(F * (1 + lo)); H.append(hs); V.append(udsving(F))
    X = np.concatenate(X); X = X[np.argsort(X[:, 0], kind="stable")]
    return navne, X, np.array(M), np.array(H), np.array(V)


GITTER = [dict(L=L, hmin=hm, c1=c1, dmin=dm, kv=kv, c2=c2, T=T, andel=an) for L, hm, c1, dm, kv, c2, T, an in itertools.product(
    (5, 20), (.0005, .001, .0015, .002), (.6, .9), (.001, .002), (0., .5, 1.), (.3, .7), (3600, 14400, 43200), (.1, .25))]
KONTI = [(145., 0, .0009, 0.), (725., 0, .0009, 0.), (145., 0, .0009, .0009), (145., 1, .0009, 0.)]


def en(d):
    n, X, M, H, V = hent(d)
    a = (X[:, 0].copy(), X[:, 4].astype(np.int64), X[:, 1].copy(), X[:, 2].copy(), X[:, 3].copy(), M, H, V)
    return d, n, np.array([[konto(*a, **g, K=K, foran=fo, taker=ta, maker=ma, start=10800) for g in GITTER] for K, fo, ta, ma in KONTI], np.float32)


def tael(A):
    """Månedsafkast (30 dage med genanlæg), snit pr. dag, plusdage og værste dag."""
    return "%+.0f%%/md, snit %+.2f%%/dag, plus %d af %d dage, værst %+.2f%%" % (100 * (np.exp(30 * np.log1p(A).mean()) - 1), 100 * A.mean(), (A > 0).sum(), len(A), 100 * A.min())


def main():
    dage = [d for d in sorted(x[:-4] for x in os.listdir(MAPPE) if x[0] == "2") if os.environ.get("FRA", "") <= d <= os.environ.get("TIL", "9")]
    t0 = time.time()
    with ProcessPoolExecutor() as ex:
        R = list(ex.map(en, dage))
    A = np.array([r[2] for r in R])
    print("KONTO", len(dage), "dage", dage[0], "til", dage[-1], "|", len(GITTER), "indstillinger | sek.", round(time.time() - t0), flush=True)
    vis = lambda g: " ".join(f"{k}={v}" for k, v in g.items())
    for c, (K, fo, ta, ma) in enumerate(KONTI):
        B = A[:, c, :, 0]
        print("KONTO -- kapital %.0f USD, maker %.2f%%, %s: snit af alle %+.2f%%/dag, andel i plus %.0f%%" % (K, 100 * ma, "lige foran den anden" if fo else "vores egen pris", 100 * B.mean(), 100 * (B.mean(0) > 0).mean()))
        for j in np.argsort(-B.mean(0))[:6]:
            x = A[:, c, j]
            print("KONTO    ", vis(GITTER[j]), "|", tael(x[:, 0]), "| handler %.0f oms. %.1fx tvang %.0f i mønter %.0f%% dybest %+.1f%%" % (x[:, 1].mean(), x[:, 2].mean(), x[:, 3].mean(), 100 * x[:, 4].mean(), 100 * x[:, 5].min()))
        for k in GITTER[0]:
            print("KONTO     efter", k, {v: "%+.2f%%" % (100 * B[:, [i for i, g in enumerate(GITTER) if g[k] == v]].mean()) for v in sorted({g[k] for g in GITTER})})


if __name__ == "__main__":
    main()
