"""Runde 13, del 14: hvor hurtig skal botten være? Den låste regel regnet i trin på 0,1 sekund med hver enkelt handel på Binance.
Botten må flytte én ordre pr. trin (Revolut X' grænse er 10 i sekundet). Et bud regnes for ramt, så snart nogen kunne sælge til os og købe billigere på Binance efter begge gebyrer.
HENT=1 henter Binances handler for dagene i DAGE og gemmer midterkursen i cachen; ellers regnes der på alt, der ligger der."""
import io
import os
import pickle
import time
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import datetime, timezone

import numba as nb
import numpy as np
from .revx2 import S, fair
from .revx4 import MAPPE, basis, samlet, udsving
from .revx6 import eget, tael
from .revx9 import VALGT, trin_af

N10 = S * 10


def midte(sym, dag):
    """(midterkurs pr. 0,1 sekund, typisk spread) fra Binances handler."""
    import pandas as pd
    for forsoeg in range(3):
        try:
            with urllib.request.urlopen(f"https://data.binance.vision/data/spot/daily/aggTrades/{sym}/{sym}-aggTrades-{dag}.zip", timeout=120) as r:
                z = zipfile.ZipFile(io.BytesIO(r.read()))
            break
        except Exception as e:
            if "404" in str(e) or forsoeg == 2:
                return None
            time.sleep(2)
    a = pd.read_csv(z.open(z.namelist()[0]), header=None, usecols=[1, 5, 6], low_memory=False)
    a = a[a[5].astype(str).str.isdigit()]
    p, t = a[1].to_numpy(float), a[5].to_numpy(np.int64).astype(float)
    salg = a[6].astype(str).str.lower().eq("true").to_numpy()                      # køberen stod i bogen: den hurtige solgte, altså budkurs
    t0 = datetime.fromisoformat(dag).replace(tzinfo=timezone.utc).timestamp()
    t = t / (1e6 if t[0] > 1e14 else 1e3) - t0
    ok = (t >= 0) & (t < S); p, t, salg = p[ok], t[ok], salg[ok]
    if len(p) < 500:
        return None
    sk = (salg[1:] != salg[:-1]) & (np.diff(t) < 1)
    sp = float(np.median(np.abs(p[1:] / p[:-1] - 1)[sk])) if sk.sum() > 50 else .0005
    k = (t * 10).astype(int); u = np.r_[np.flatnonzero(np.diff(k)), len(k) - 1]     # sidste handel i hvert trin
    m = np.full(N10, np.nan, np.float32); m[k[u]] = p[u] * np.where(salg[u], 1 + sp / 2, 1 - sp / 2)
    i = np.where(np.isnan(m), 0, np.arange(N10)); np.maximum.accumulate(i, out=i)
    m = m[i]; m[np.isnan(m)] = m[np.isfinite(m)][0]
    return m, sp


def hent(dag):
    D = pickle.load(open(f"{MAPPE}/{dag}.pkl", "rb"))
    b = list(dict.fromkeys(p.split("/")[0] for p in D)) + ["EUR", "BTC"]
    t0 = time.time()
    with ProcessPoolExecutor(4) as ex:
        R = dict(zip(b, ex.map(midte, [x + "USDT" for x in b], [dag] * len(b))))
    R = {k: v for k, v in R.items() if v is not None}
    pickle.dump(R, open(f"{MAPPE}/m{dag}.pkl", "wb"))
    print("MS", dag, len(R), "af", len(b), "mønter, spread på Binance (median) %.3f%%" % (100 * np.median([v[1] for v in R.values()])), "sek.", round(time.time() - t0), flush=True)


@nb.njit(cache=True)
def konto(t, w, p, q, sg, M, sp, H, V, trin, lat, hmin, c1, dmin, kv, c2, T, andel, K, maker, arb, likv, tol, taker=.0009, start=108000):
    """Giver (afkast, handler, omsætning, ramt, flytninger, nye ordrer, gevinster, tab, tab på ramte bud målt straks)."""
    P, N = M.shape[0], len(t)
    inv, ind, bid, ask, rest, ko = np.zeros(P), np.zeros(P), np.zeros(P), np.zeros(P), np.zeros(P), np.zeros(P)
    cash, n, oms, na, fl, ny, vin, tab, i, rt = K, 0, 0., 0, 0, 0, 0., 0., 0, 0.
    aktive = 1
    while i < N and t[i] * 10 < start:
        i += 1
    slut = (S - 61) * 10
    for g in range(start, slut + 1):
        k, sk, sg_ = g - lat, (g - lat) // 10, g // 10
        bedst, hvem, hvad, akt, bundet, bf = 0., -1, 0, 0, 0., 0.
        for j in range(P):
            bf += rest[j]                                                       # penge bundet i åbne bud
        for j in range(P):
            m, h = M[j, k], H[j, sk]
            if inv[j] > 0 and (g - ind[j] > T * 10 or g == slut):
                x = M[j, g] * (1 - max(H[j, sg_], .0005) - taker)
                y = inv[j] * x - ko[j]; ko[j] = 0.; vin += max(y, 0.); tab += max(-y, 0.)
                cash += inv[j] * x; oms += inv[j] * x; inv[j] = 0.; ask[j] = 0.; ny += 1
            bundet += rest[j]
            b = 0.
            if h >= hmin and h > 0 and sg_ < S - 3600 and inv[j] * m < andel * K * .8:
                b = m * (1 - max(dmin, c1 * h, kv * V[j, sk])); akt += 1
            z = 0.
            if b > 0:
                if rest[j] <= 0:
                    z = 1. if min(cash - bf, cash / aktive, andel * K - inv[j] * b) > .5 else 0.
                elif bid[j] > b * (1 + tol):
                    z = 2. + 1e3 * (bid[j] / b - 1)
                elif bid[j] < b * (1 - 2 * tol):
                    z = .5
            elif rest[j] > 0:
                z = 1.5
            if z > bedst:
                bedst, hvem, hvad = z, j, 0
            if inv[j] > 0:
                a = m * (1 + (max(c2 * h, .0002) if g - ind[j] < T * 5 else 0.))
                z = 0.
                if ask[j] <= 0:
                    z = 1.6
                elif ask[j] < a * (1 - tol):
                    z = 2. + 1e3 * (a / ask[j] - 1)
                elif ask[j] > a * (1 + 2 * tol):
                    z = .9
                if z > bedst:
                    bedst, hvem, hvad = z, j, 1
        aktive = max(akt, 1)
        if hvem >= 0:
            j = hvem; m, h = M[j, k], H[j, sk]; fl += 1
            if hvad == 0:
                var = rest[j] > 0
                bundet -= rest[j]; rest[j] = bid[j] = 0.
                if h >= hmin and h > 0 and sg_ < S - 3600 and inv[j] * m < andel * K * .8:
                    b = m * (1 - max(dmin, c1 * h, kv * V[j, sk]))
                    b = np.floor(b / trin[j] + 1e-9) * trin[j] if trin[j] > 0 else b
                    v = min(cash - bundet, cash / aktive, andel * K - inv[j] * b)
                    if v > .5:
                        rest[j] = v; bid[j] = b; ny += not var
            else:
                ny += ask[j] <= 0
                a = m * (1 + (max(c2 * h, .0002) if g - ind[j] < T * 5 else 0.))
                ask[j] = np.ceil(a / trin[j] - 1e-9) * trin[j] if trin[j] > 0 else a
        for j in range(P):
            if rest[j] > 0 and bid[j] > M[j, g] * (1 + sp[j] / 2 + arb):
                rt += rest[j] * (bid[j] / M[j, g] - 1)
                if likv:
                    x = rest[j] / bid[j] * M[j, g] * (1 - max(H[j, sg_], .0005) - taker) - rest[j] * (1 + maker)
                    cash += x; vin += max(x, 0.); tab += max(-x, 0.); oms += 2 * rest[j]; n += 2
                else:
                    if inv[j] <= 0:
                        ind[j] = g
                    inv[j] += rest[j] / bid[j]; ko[j] += rest[j] * (1 + maker); cash -= rest[j] * (1 + maker); oms += rest[j]; n += 1
                na += 1; rest[j] = 0.
            if inv[j] > 0 and ask[j] > 0 and ask[j] < M[j, g] * (1 - sp[j] / 2 - arb):
                x = inv[j] * ask[j] * (1 - maker); y = x - ko[j]; ko[j] = 0.; vin += max(y, 0.); tab += max(-y, 0.)
                cash += x; oms += x; inv[j] = 0.; ask[j] = 0.; n += 1; na += 1
        while i < N and t[i] * 10 < g + 1:
            j = w[i]
            if sg[i] < 0:
                if rest[j] > 0 and p[i] < bid[j] * (1 - 2e-5):
                    v = min(rest[j] / bid[j], q[i]) * bid[j]
                    if inv[j] <= 0:
                        ind[j] = g
                    inv[j] += v / bid[j]; ko[j] += v * (1 + maker); cash -= v * (1 + maker); oms += v; rest[j] -= v; n += 1
                    if rest[j] < .5:
                        rest[j] = 0.
            elif inv[j] > 0 and ask[j] > 0 and p[i] > ask[j] * (1 + 2e-5):
                v = min(inv[j], q[i])
                y = v * ask[j] * (1 - maker) - ko[j] * v / inv[j]; ko[j] *= 1 - v / inv[j]; vin += max(y, 0.); tab += max(-y, 0.)
                inv[j] -= v; cash += v * ask[j] * (1 - maker); oms += v * ask[j]; n += 1
                if inv[j] * ask[j] < K * 2e-4:
                    x = inv[j] * ask[j] * (1 - H[j, sg_] - taker); y = x - ko[j]; ko[j] = 0.; vin += max(y, 0.); tab += max(-y, 0.)
                    cash += x; inv[j] = 0.; ask[j] = 0.
            i += 1
    return cash / K - 1, n, oms / K, na, fl, ny, vin / K, tab / K, rt / K


def klar(dag):
    """Parrenes midterkurs pr. 0,1 sekund i egen valuta, handler m.m."""
    D, R = pickle.load(open(f"{MAPPE}/{dag}.pkl", "rb")), pickle.load(open(f"{MAPPE}/m{dag}.pkl", "rb"))
    B = {k: v[0][9::10].astype(float) for k, v in R.items()}
    D = {s: x for s, x in D.items() if s.split("/")[0] in B and len(x) >= 20}
    ba = {q: basis(D, B, q) for q in ("USD", "EUR") if any(s.endswith(q) for s in D)}
    navne, M, H, V, X, sp = [], [], [], [], [], []
    for s, x in D.items():
        b, q = s.split("/")
        F = fair(D, B, s) * ba[q]
        if not np.isfinite(F).all():
            continue
        lo, hs = eget(x, F); z = samlet(x)
        m = R[b][0].astype(float)
        if q == "EUR":
            m = m / R["EUR"][0]
        M.append((m * np.repeat(ba[q] * (1 + lo), 10)).astype(np.float32)); H.append(hs); V.append(udsving(F)); sp.append(R[b][1])
        X.append(np.c_[z, np.full(len(z), len(navne))]); navne.append(s)
    X = np.concatenate(X); X = X[np.argsort(X[:, 0], kind="stable")]
    return navne, X, np.array(M), np.array(H), np.array(V), np.array(sp)


KONTI = {"145 USD": (145., 0., 0), "725 USD": (725., 0., 0), "725 USD, hård": (725., 0., 1), "145 USD, hård": (145., 0., 1), "725 USD, gebyr 0,09 %": (725., .0009, 0)}
LAT = (2, 3, 5, 10, 20)


def en(x):
    d, trin = x
    n, X, M, H, V, sp = klar(d)
    a = (X[:, 0].copy(), X[:, 4].astype(np.int64), X[:, 1].copy(), X[:, 2].copy(), X[:, 3].copy(), M, sp, H, V, np.array([trin.get(s, 0.) for s in n]))
    v = {k: VALGT[k] for k in ("hmin", "c1", "dmin", "kv", "c2", "T", "andel")}
    return [[konto(*a, lat=la, **v, K=K, maker=ma, arb=.0011, likv=li, tol=.0003) for la in LAT] for K, ma, li in KONTI.values()]


def main():
    if os.environ.get("HENT"):
        for d in os.environ["DAGE"].split(","):
            if os.path.exists(f"{MAPPE}/{d}.pkl"):
                hent(d)
    dage = [d for d in sorted(x[1:-4] for x in os.listdir(MAPPE) if x.startswith("m2"))]
    trin = trin_af(); t0 = time.time()
    with ProcessPoolExecutor(3) as ex:
        A = np.array(list(ex.map(en, [(d, trin) for d in dage])))
    pickle.dump((dage, list(KONTI), LAT, A), open(f"{MAPPE}/msres_{dage[0]}_{dage[-1]}.pkl", "wb"))
    print("MS", len(dage), "dage", dage, "sek.", round(time.time() - t0))
    for c, navn in enumerate(KONTI):
        for b, la in enumerate(LAT):
            x = A[:, c, b]
            print("MS %-22s forsinkelse %.1f s | %s | handler %.0f oms. %.1fx ramt %.0f (%.2f%%), flytninger %.0f nye %.0f, gevinster %.2f%% tab %.2f%% | %s" % (
                navn, la / 10, tael(x[:, 0]), x[:, 1].mean(), x[:, 2].mean(), x[:, 3].mean(), 100 * x[:, 8].mean(), x[:, 4].mean(), x[:, 5].mean(), 100 * x[:, 6].mean(), 100 * x[:, 7].mean(), " ".join("%+.2f" % (100 * q) for q in x[:, 0])), flush=True)


if __name__ == "__main__":
    main()
