"""Runde 13, del 12: endelig prøve af én lille konto med faste bud på Revolut X. Fast opdeling, bestemt på forhånd: valg januar-juni, tjek juli-september, låst oktober-december 2026.
FASE=valg viser kun de første, FASE=tjek kun de næste, FASE=laast kun de sidste (én gang, for én regel)."""
import itertools
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numba as nb
import numpy as np
from .revx2 import S
from .revx4 import MAPPE
from .revx6 import hent, tael


@nb.njit(cache=True)
def konto(t, w, p, q, sg, M, H, V, trin, L, hmin, c1, dmin, kv, c2, T, andel, K, maker, arb, likv, taker=.0009, start=10800):
    """Giver (afkast, handler, omsætning/kapital, tvangssalg, snit af andel i mønter, dybeste punkt, antal ramt af andre), og resultat pr. par i % af kapitalen."""
    P, N = M.shape[0], len(t)
    inv, ind, bid, ask, rest, res, ko = np.zeros(P), np.zeros(P), np.zeros(P), np.zeros(P), np.zeros(P), np.zeros(P), np.zeros(P)
    cash, n, oms, tv, tid, dyb, i, tr, na, vin, tab = K, 0, 0., 0, 0., 0., 0, 0, 0, 0., 0.
    while i < N and t[i] < start:
        i += 1
    for g in range(start, S - 60):
        k, aktive, slut = g - L, 0, g >= S - 61
        for j in range(P):
            m, h = M[j, k], H[j, k]
            bid[j] = ask[j] = rest[j] = 0.
            if inv[j] > 0:
                alder = g - ind[j]
                if alder > T or slut:
                    x = M[j, g] * (1 - max(H[j, g], .0005) - taker)
                    y = inv[j] * x - ko[j]; ko[j] = 0.
                    vin += max(y, 0.); tab += max(-y, 0.)
                    cash += inv[j] * x; oms += inv[j] * x; res[j] += inv[j] * x; inv[j] = 0.; tv += 1
                else:
                    a = m * (1 + (max(c2 * h, .0002) if alder < T * .5 else 0.))
                    ask[j] = np.ceil(a / trin[j] - 1e-9) * trin[j] if trin[j] > 0 else a
            if h >= hmin and h > 0 and g < S - 3600 and inv[j] * m < andel * K * .8:
                b = m * (1 - max(dmin, c1 * h, kv * V[j, k]))
                bid[j] = np.floor(b / trin[j] + 1e-9) * trin[j] if trin[j] > 0 else b
                aktive += 1
        for j in range(P):
            if bid[j] > 0:
                rest[j] = min(cash / aktive, andel * K - inv[j] * bid[j])
                if bid[j] > M[j, g] * (1 + arb):
                    if inv[j] <= 0:
                        ind[j] = g
                    if likv:                                                      # hård: tabet tages med det samme, ingen gevinst hvis kursen hopper tilbage
                        x = rest[j] / bid[j] * M[j, g] * (1 - max(H[j, g], .0005) - taker) - rest[j] * (1 + maker)
                        cash += x; res[j] += x; oms += 2 * rest[j]; n += 2; vin += max(x, 0.); tab += max(-x, 0.)
                    else:
                        inv[j] += rest[j] / bid[j]; ko[j] += rest[j] * (1 + maker); cash -= rest[j] * (1 + maker); res[j] -= rest[j] * (1 + maker); oms += rest[j]; n += 1
                    na += 1; rest[j] = 0.
            if inv[j] > 0 and ask[j] > 0 and ask[j] < M[j, g] * (1 - arb):
                x = inv[j] * ask[j]
                y = x * (1 - maker) - ko[j]; ko[j] = 0.; vin += max(y, 0.); tab += max(-y, 0.)
                cash += x * (1 - maker); res[j] += x * (1 - maker); oms += x; inv[j] = 0.; n += 1; na += 1
        while i < N and t[i] < g + 1:
            j = w[i]
            if sg[i] < 0:
                if rest[j] > 0 and p[i] < bid[j] * (1 - 2e-5):
                    v = min(rest[j] / bid[j], q[i]) * bid[j]
                    if inv[j] <= 0:
                        ind[j] = g
                    inv[j] += v / bid[j]; ko[j] += v * (1 + maker); cash -= v * (1 + maker); res[j] -= v * (1 + maker); oms += v; rest[j] -= v; n += 1
                    if rest[j] < K * 1e-4:
                        rest[j] = 0.
            elif inv[j] > 0 and ask[j] > 0 and p[i] > ask[j] * (1 + 2e-5):
                v = min(inv[j], q[i])
                y = v * ask[j] * (1 - maker) - ko[j] * v / inv[j]; ko[j] *= 1 - v / inv[j]; vin += max(y, 0.); tab += max(-y, 0.)
                inv[j] -= v; cash += v * ask[j] * (1 - maker); res[j] += v * ask[j] * (1 - maker); oms += v * ask[j]; n += 1
                if inv[j] * ask[j] < K * 2e-4:
                    x = inv[j] * ask[j] * (1 - H[j, g] - taker)
                    y = x - ko[j]; ko[j] = 0.; vin += max(y, 0.); tab += max(-y, 0.)
                    cash += x; res[j] += x; inv[j] = 0.
            i += 1
        if g % 60 == 0:
            e = cash
            for j in range(P):
                e += inv[j] * M[j, g]
            dyb = min(dyb, e / K - 1); tid += 1 - cash / e; tr += 1
    return (cash / K - 1, n, oms / K, tv, tid / max(tr, 1), dyb, na, vin / K, tab / K), res / K


GITTER = [dict(L=L, hmin=hm, c1=.9, dmin=dm, kv=kv, c2=c2, T=14400, andel=an) for L, hm, dm, kv, c2, an in itertools.product(
    (1, 2, 4), (.0005, .001, .0015), (.0015, .0025), (.5, 1., 1.5, 2.), (.4, .7, 1.), (.1, .25))]
KONTI = {"145 USD": (145., 0., .001, 0), "725 USD": (725., 0., .001, 0), "725 USD, hård (ramt = tab med det samme)": (725., 0., .001, 1), "725 USD, gebyr 0,09 % på faste bud": (725., .0009, .001, 0)}
# Valgt kl. 15.47 UTC den 22. dec. 2026 ud fra januar-juni alene, før juli-december var set: bedst i den hårde regning og i toppen af alle fire konti.
VALGT = dict(L=1, hmin=.001, c1=.9, dmin=.0025, kv=1., c2=.7, T=14400, andel=.25)
FASER = {"valg": ("2026-01-01", "2026-06-30"), "tjek": ("2026-07-01", "2026-09-30"), "laast": ("2026-10-01", "2026-12-31")}


def trin_af():
    try:
        from .revx import get
        P = get("/1.0/public/configuration/pairs", region="EEA")
        P = P.get("data", P)
        return {k: float(v["quote_step"]) for k, v in P.items()}
    except Exception as e:
        print("KONTO kurstrin mangler:", repr(e)[:100])
        return {}


def en(x):
    d, trin, G = x
    n, X, M, H, V = hent(d)
    tr = np.array([trin.get(s, 0.) for s in n])
    a = (X[:, 0].copy(), X[:, 4].astype(np.int64), X[:, 1].copy(), X[:, 2].copy(), X[:, 3].copy(), M, H, V, tr)
    U = [[konto(*a, **g, K=K, maker=ma, arb=ar, likv=li) for g in G] for K, ma, ar, li in KONTI.values()]
    return d, n, np.array([[u[0] for u in r] for r in U]), np.array([[u[1] for u in r] for r in U], np.float32)


def koer(G, fra, til):
    dage = [d for d in sorted(x[:-4] for x in os.listdir(MAPPE) if x[0] == "2") if fra <= d <= til]
    trin = trin_af()
    with ProcessPoolExecutor() as ex:
        return dage, list(ex.map(en, [(d, trin, G) for d in dage]))


def main():
    fase = os.environ.get("FASE", "valg")
    G = GITTER
    if fase == "laast":                                                    # kun den valgte regel vises for den låste periode
        G = [dict(VALGT, L=lag) for lag in (1, 2)]
    t0 = time.time()
    dage, R = koer(G, *FASER[fase])
    A = np.array([r[2] for r in R])                                        # dag x konto x indstilling x tal
    print("KONTO", fase, len(dage), "dage", dage, "|", len(G), "indstillinger | par pr. dag", [len(r[1]) for r in R], "| sek.", round(time.time() - t0), flush=True)
    vis = lambda g: " ".join(f"{k}={v}" for k, v in g.items())
    if VALGT in G:
        for lag in sorted({g["L"] for g in G}):
            j = G.index(dict(VALGT, L=lag))
            for c, navn in enumerate(KONTI):
                x = A[:, c, j]
                print("VALGT L=%d %-42s | %s | uden bedste dag %+.2f%% | handler %.0f oms. %.1fx i mønter %.0f%% dybest %+.1f%% ramt %.0f, gevinster %.2f%% tab %.2f%% pr. dag | dage: %s" % (
                    lag, navn, tael(x[:, 0]), 100 * np.sort(x[:, 0])[:-1].mean(), x[:, 1].mean(), x[:, 2].mean(), 100 * x[:, 4].mean(), 100 * x[:, 5].min(), x[:, 6].mean(), 100 * x[:, 7].mean(), 100 * x[:, 8].mean(), " ".join("%+.2f" % (100 * q) for q in x[:, 0])), flush=True)
    if fase == "laast":
        s = {}
        for r in R:
            for a, q in zip(r[1], r[3][1, 0]):
                s.setdefault(a, []).append(100 * float(q))
        o = sorted(s, key=lambda a: -sum(s[a]))
        print("VALGT bidrag pr. par i alt (725 USD): " + ", ".join("%s %+.2f (%d d)" % (a, sum(s[a]), len(s[a])) for a in o[:14]), "...", ", ".join("%s %+.2f" % (a, sum(s[a])) for a in o[-8:]))
        return
    for c, navn in enumerate(KONTI):
        B = A[:, c, :, 0]
        print("KONTO --", navn, ": snit af alle %+.2f%%/dag, andel i plus %.0f%%" % (100 * B.mean(), 100 * (B.mean(0) > 0).mean()))
        for j in np.argsort(-B.mean(0))[:6]:
            x = A[:, c, j]
            print("KONTO    ", vis(G[j]), "|", tael(x[:, 0]), "| handler %.0f oms. %.1fx tvang %.0f i mønter %.0f%% dybest %+.1f%% ramt %.0f, gevinster %.2f%% tab %.2f%% pr. dag" % (
                x[:, 1].mean(), x[:, 2].mean(), x[:, 3].mean(), 100 * x[:, 4].mean(), 100 * x[:, 5].min(), x[:, 6].mean(), 100 * x[:, 7].mean(), 100 * x[:, 8].mean()), "| dage:", " ".join("%+.2f" % (100 * q) for q in x[:, 0]))
        if len(G) > 1:
            for k in G[0]:
                v = sorted({g[k] for g in G})
                if len(v) > 1:
                    print("KONTO     efter", k, {w: "%+.2f%%" % (100 * B[:, [i for i, g in enumerate(G) if g[k] == w]].mean()) for w in v})
        j = int(np.argmax(B.mean(0)))
        s = {}
        for r in R:
            for a, q in zip(r[1], r[3][c, j]):
                s.setdefault(a, []).append(100 * float(q))
        o = sorted(s, key=lambda a: -sum(s[a]))
        print("KONTO     bidrag pr. par i alt (%, bedste indstilling):", ", ".join("%s %+.2f (%d d)" % (a, sum(s[a]), len(s[a])) for a in o[:12]), "...", ", ".join("%s %+.2f" % (a, sum(s[a])) for a in o[-8:]), flush=True)


if __name__ == "__main__":
    main()
