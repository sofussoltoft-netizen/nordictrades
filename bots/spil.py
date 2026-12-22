"""Runde 6: "aktier i spil" (størst handel i åbningen i forhold til normalt). Åbningsudbrud (Zarattini m.fl. 2024) og andre daytrading-regler på minutkurser.
Valg 2016-20, tjek 2021-23. 2024-26 kun med LAAST=1. Alt lukkes samme dag."""
import os
import pickle
from datetime import date

import numba as nb
import numpy as np

LAAST = bool(os.environ.get("LAAST"))


def load():
    """Alle (dag, aktie) i rækkefølge efter volumen: tabeller med dag, plads, RV, ATR, forrige luk, minutkurser og sidste minut."""
    kal = pickle.load(open("spildata/kalender.pkl", "rb"))
    H, X = [], []
    for y in range(2016, 2027 if LAAST else 2024):
        for d, (L, x) in sorted(pickle.load(open(f"spildata/minut{y}.pkl", "rb")).items()):
            iso = str(date.fromordinal(d))
            n = int(kal[iso][:2]) * 60 + int(kal[iso][-2:]) - 570
            for i, (rv, s, op, pc, atr, vol) in enumerate(L):
                a = x[i]
                if np.isnan(a[:5, 3]).all() or np.isnan(a[:n, 3]).mean() > .5:
                    continue
                H.append((d, i, rv, atr, pc, vol, n, zlib(s)))
                X.append(a)
    X = np.array(X, np.float32)
    fyld(X)
    return np.array(H, float), X


def zlib(s):
    import zlib as z
    return z.crc32(s.encode()) % 1000003


@nb.njit(parallel=True, cache=True)
def fyld(X):
    for i in nb.prange(len(X)):
        k = 0
        while np.isnan(X[i, k, 3]):
            k += 1
        for t in range(k):
            X[i, t, :4] = X[i, k, 0]; X[i, t, 4] = 0
        for t in range(k + 1, 390):
            if np.isnan(X[i, t, 3]):
                X[i, t, :4] = X[i, t - 1, 3]; X[i, t, 4] = 0


@nb.njit(parallel=True, cache=True)
def udbrud(X, atr, slut, m, s, tgt, sl, vent):
    """Stop-ordre ved kanten af de første m minutter i den retning, de gik. Stop s x ATR (0 = kantens anden side). Giver (retning, brutto, stopafstand, indgangsminut, udgangsminut)."""
    ud = np.zeros((len(X), 5))
    for i in nb.prange(len(X)):
        x, n = X[i], int(slut[i])
        o, c = x[0, 0], x[m - 1, 3]
        if o == c:
            continue
        z = 1. if c > o else -1.
        kant = x[:m, 1].max() if z > 0 else x[:m, 2].min()
        anden = x[:m, 2].min() if z > 0 else x[:m, 1].max()
        for t in range(m, min(n - 5, vent)):
            hi, lo = x[t, 1], x[t, 2]
            if z > 0 and hi >= kant or z < 0 and lo <= kant:
                ind = max(kant, x[t, 0]) if z > 0 else min(kant, x[t, 0])
                af = s * atr[i] if s > 0 else abs(ind - anden)
                af = max(af, .001 * ind)
                stop, maal = ind - z * af, ind + z * tgt * af if tgt > 0 else z * 1e9
                p, u = 0., t
                for v in range(t, n):
                    h, l, op = x[v, 1], x[v, 2], x[v, 0]
                    if z > 0 and l <= stop or z < 0 and h >= stop:
                        p = stop if v == t else (min(stop, op) if z > 0 else max(stop, op)); u = v
                        break
                    if v > t and (z > 0 and h >= maal or z < 0 and l <= maal):
                        p = maal; u = v
                        break
                if p == 0:
                    p, u = x[n - 1, 3], n - 1
                ud[i, 0], ud[i, 1], ud[i, 2], ud[i, 3], ud[i, 4] = z, z * (p / ind - 1), af / ind, t, u
                break
    return ud


@nb.njit(parallel=True, cache=True)
def marked(X, atr, slut, z, t0, s, ind_til, sp):
    """Køb/short til markedspris ved åbningen af minut t0. Stop s x ATR (0 = intet). Ud efter ind_til minutter eller ved luk; sp=1: ud når minuttet lukker på den forkerte side af snitprisen."""
    ud = np.zeros((len(X), 5))
    for i in nb.prange(len(X)):
        if z[i] == 0 or t0 >= slut[i] - 5:
            continue
        x, n = X[i], int(min(slut[i], t0 + ind_til))
        ind = x[t0, 0]
        af = (s if s > 0 else 1.) * atr[i]
        stop = ind - z[i] * af if s > 0 else -z[i] * 1e9
        pv, vv = 0., 0.
        for t in range(t0):
            pv += (x[t, 1] + x[t, 2] + x[t, 3]) / 3 * x[t, 4]; vv += x[t, 4]
        p, u = 0., n - 1
        for v in range(t0, n):
            if z[i] > 0 and x[v, 2] <= stop or z[i] < 0 and x[v, 1] >= stop:
                p = (min(stop, x[v, 0]) if z[i] > 0 else max(stop, x[v, 0])) if v > t0 else stop; u = v
                break
            pv += (x[v, 1] + x[v, 2] + x[v, 3]) / 3 * x[v, 4]; vv += x[v, 4]
            if sp and v < n - 1 and z[i] * (x[v, 3] - pv / max(vv, 1.)) < 0:
                p = x[v + 1, 0]; u = v + 1
                break
        if p == 0:
            p = x[n - 1, 3]
        ud[i, 0], ud[i, 1], ud[i, 2], ud[i, 3], ud[i, 4] = z[i], z[i] * (p / ind - 1), af / ind, t0, u
    return ud


@nb.njit(cache=True)
def konto(ud, dag, plads, rv, omk, nd, topn, rvmin, side, risiko, loft):
    """Afkast pr. dag: hver handel får 1/topn af kontoen gange min(loft, risiko/stopafstand)."""
    r, n = np.zeros(nd), 0
    for i in range(len(ud)):
        if ud[i, 0] == 0 or plads[i] >= topn or rv[i] < rvmin or side and ud[i, 0] != side:
            continue
        w = min(loft, risiko / ud[i, 2]) / topn
        r[int(dag[i])] += w * (ud[i, 1] - 2 * omk[i])
        n += 1
    return r, n


def sh(v):
    return v.mean() / max(v.std(), 1e-12) * 252 ** .5


def main():
    H, X = load()
    d, plads, rv, atr, pc, vol, slut, _ = H.T
    u, dag = np.unique(d, return_inverse=True)
    y = np.array([date.fromordinal(int(q)).year for q in u])
    px = X[:, 0, 0].astype(float)
    print(len(X), "aktiedage,", len(u), "dage; ATR/kurs median %.1f%%, kurs median %.0f USD" % (100 * np.median(atr / px), np.median(px)), flush=True)
    # pr. side: halvt spread + glidning. Normal: 1 cent eller 0,03 % (det største) + 1 % af ATR, plus kurtage 0,0035 USD pr. aktie. Hård: det dobbelte.
    OMK = {"ingen": np.zeros(len(px)), "kurtage": .0035 / px, "normal": np.maximum(.01 / px, .0003) + .01 * atr / px + .0035 / px}
    OMK["hård"] = 2 * OMK["normal"]
    P = [("valg", y <= 2020), ("tjek", (y >= 2021) & (y <= 2023))] + ([("låst", y >= 2024)] if LAAST else [])

    def rk(ud, topn, rvmin, side, on, risiko=.01, loft=4.):
        return konto(ud, dag, plads, rv, OMK[on], len(u), topn, rvmin, side, risiko, loft)
    print("== åbningsudbrud som i artiklen: Sharpe uden omkostninger / kun kurtage / normal / hård")
    for m in (5, 15, 30, 60):
        for s in (.05, .1, .2, .4, .8, 0):
            ud = udbrud(X, atr, slut, m, s, 0, 0, 390)
            a = ud[:, 0] != 0
            for topn, rvmin in ((20, 1.), (5, 1.), (3, 5.)):
                L = {on: rk(ud, topn, rvmin, 0, on) for on in OMK}
                print("  %2d min, stop %.2f ATR, top %2d, rv>%.0f:" % (m, s, topn, rvmin), " | ".join(n + " " + " / ".join("%5.2f" % sh(L[on][0][z]) for on in OMK) for n, z in P),
                      "| %%/md kun kurtage %s normal %s" % tuple(" ".join("%.1f" % (2100 * L[on][0][z].mean()) for n, z in P) for on in ("kurtage", "normal")), "| køb/short normal", " ".join("%.2f/%.2f" % tuple(sh(rk(ud, topn, rvmin, q, "normal")[0][z]) for q in (1, -1)) for n, z in P),
                      "| træf %.0f%%, stop %.2f%% af kursen" % (100 * (ud[a, 1] > 0).mean(), 100 * np.median(ud[a, 2])) if topn == 20 else "", flush=True)
    # gitter
    K, R = [], []

    def gem(navn, ud):
        for topn in (1, 3, 5, 10, 20):
            for rvmin in (1., 3., 8.):
                for side in (0, 1, -1):
                    r, n = rk(ud, topn, rvmin, side, "normal")
                    r2, _ = rk(ud, topn, rvmin, side, "hård")
                    if n > 300:
                        K.append(navn + ("top %d" % topn, "rv>%.0f" % rvmin, ("begge", "køb", "short")[side]))
                        R.append([sh(r[z]) for _, z in P] + [sh(r2[z]) for _, z in P] + [2100 * r[z].mean() for _, z in P])
    for m in (5, 15, 30):
        for s in (.05, .1, .2, .4, .8, 0):
            for tgt in (0, 2, 5, 10):
                for vent in (60, 390):
                    gem(("udbrud", m, "stop %.2f" % s, "mål %dR" % tgt, "vent %d" % vent), udbrud(X, atr, slut, m, s, tgt, 0, vent))
    tp = (X[:, :, 1] + X[:, :, 2] + X[:, :, 3]) / 3
    cv, cpv = np.cumsum(X[:, :, 4], 1, dtype=float), np.cumsum(tp * X[:, :, 4], 1, dtype=float)
    for t0 in (5, 10, 15, 30, 60, 120, 240):
        nu, op = X[:, t0 - 1, 3].astype(float), px
        S = {"fra åbning": (nu - op) / atr, "fra i går": (nu - pc) / atr, "fra snitpris": (nu - cpv[:, t0 - 1] / np.maximum(cv[:, t0 - 1], 1)) / atr}
        for sn, v in S.items():
            for q in (0., .25, .5, 1., 2.):
                z = np.where(np.abs(v) > q, np.sign(v), 0.)
                if (z != 0).sum() < 500:
                    continue
                for dn, f in (("med", 1), ("imod", -1)):
                    for s in (.1, .25, .5, 1., 0.):
                        for til, sp in ((390, 0), (60, 0), (390, 1)):
                            if sp and f < 0:
                                continue
                            gem((sn, "minut %d" % t0, "over %.2f ATR" % q, dn, "stop %.2f" % s, "ud %s" % ("snitpris" if sp else til)), marked(X, atr, slut, z * f, t0, s, til, sp))
    R = np.array(R)
    k = len(P)
    print(f"\n== gitter: {len(K)} varianter. Sharpe>1,5 i valg {(R[:, 0] > 1.5).sum()}, også tjek {((R[:, 0] > 1.5) & (R[:, 1] > 1.5)).sum()}, begge hårdt {((R[:, k] > 1.5) & (R[:, k + 1] > 1.5)).sum()}")
    o = np.argsort(-R[:, 0])
    for n in (20, 100, 1000):
        print("  de %d bedste i valget: %.2f -> tjek %.2f (hård %.2f -> %.2f)" % (n, R[o[:n], 0].mean(), R[o[:n], 1].mean(), R[o[:n], k].mean(), R[o[:n], k + 1].mean()))
    for i in np.argsort(-np.minimum(R[:, 0], R[:, 1]))[:40]:
        print("  Sharpe", " / ".join("%.2f" % q for q in R[i, :k]), "hård", " / ".join("%.2f" % q for q in R[i, k:2 * k]), "%/md", " / ".join("%.1f" % q for q in R[i, 2 * k:]), K[i])
    for titel, f in (("familie", lambda q: (q[0], q[3] if q[0] != "udbrud" else "", q[-1])), ("tid", lambda q: (q[0], q[1], q[3] if q[0] != "udbrud" else "")), ("antal", lambda q: (q[0], q[-3], q[-2]))):
        G = {}
        for i, q in enumerate(K):
            G.setdefault(f(q), []).append(i)
        print("  -- snit pr.", titel)
        for q, ix in sorted(G.items(), key=lambda z: -R[z[1], 0].mean())[:16]:
            print("    ", " ".join("%5.2f" % v for v in R[ix, :2 * k].mean(0)), q, len(ix))


if __name__ == "__main__":
    main()
