"""Runde 4b: flere systemer på de samme billige markeder. Støjbånd (Zarattini m.fl. 2024) i fuldt gitter, aktier mod hinanden, par og signaler fra ét marked til et andet.
Valg 2016-20, tjek 2021-23. 2024-26 indlæses ikke."""
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import date

import numba as nb
import numpy as np
from .billig import AKTIE, HAARD, OMK, lagm, load, rules

AAR = range(2016, 2024)


@nb.njit(cache=True)
def stoej(C, vw, op, pc, sig, mu, ev, ud):
    D, T = C.shape
    p = np.zeros((D, T))
    for d in range(D):
        s = 0.
        if not (sig[d, T - 1] > 0 and pc[d] > 0):
            continue
        hi, lo = max(op[d], pc[d]), min(op[d], pc[d])
        for t in range(T):
            if t % ev == ev - 1:
                u, l, c, v = hi * (1 + mu * sig[d, t]), lo * (1 - mu * sig[d, t]), C[d, t], vw[d, t]
                if ud == 0:
                    if s > 0 and c < max(u, v) or s < 0 and c > min(l, v): s = 0
                elif ud == 1:
                    if s > 0 and c < u or s < 0 and c > l: s = 0
                elif ud == 3:
                    if s > 0 and c < v or s < 0 and c > v: s = 0
                if c > u and s <= 0 and (ud != 0 or c > v): s = 1
                elif c < l and s >= 0 and (ud != 0 or c < v): s = -1
            p[d, t] = s
    return p


def grund(a):
    O, H, L, C, V = (a[:, :, i] for i in range(5))
    r = np.concatenate([O[:, 1:] / O[:, :-1] - 1, C[:, -1:] / O[:, -1:] - 1], 1)
    pc = np.r_[np.nan, C[:-1, -1]]
    vw = np.cumsum((H + L + C) / 3 * V, 1) / np.maximum(np.cumsum(V, 1), 1)
    dr = np.r_[np.nan, C[1:, -1] / C[:-1, -1] - 1]
    s14 = np.full(len(C), np.nan)
    for i in range(15, len(C)):
        s14[i] = dr[i - 14:i].std()
    return O, C, r, pc, vw, s14


def netto(p, r, m):
    """(gevinst, handler) pr. dag for køb og short hver for sig; m er størrelsen den dag."""
    h = np.zeros_like(p)
    h[:, 1:] = p[:, :-1]
    ud = []
    for q in (np.maximum(h, 0), np.minimum(h, 0)):
        t = np.abs(np.diff(q, axis=1, prepend=0)).sum(1) + np.abs(q[:, -1])
        ud.append(((q * r).sum(1) * m, t * m))
    return ud


def en_stoej(x):
    s, ds, a, c = x
    O, C, r, pc, vw, s14 = grund(a)
    vt = np.nan_to_num(np.minimum(4, .02 / s14))
    ab, ud = np.abs(C / O[:, :1] - 1), []
    for n in (14, 30, 60, 90):
        sig = lagm(ab, n)
        for mu in (.5, .75, 1., 1.25, 1.5, 2.):
            for ev in (1, 3, 6, 12):
                for ex in range(4):
                    p = stoej(C, vw, O[:, 0], pc, sig, mu, ev, ex)
                    for vn, m in (("fast", np.ones(len(C))), ("volstyret", vt)):
                        (gl, tl), (gs, ts) = netto(p, r, m)
                        for rn, g, t in (("begge", gl + gs, tl + ts), ("koeb", gl, tl), ("short", gs, ts)):
                            ud.append(((s, n, mu, ev * 5, ("baand+snitpris", "baand", "modsat baand", "snitpris")[ex], vn, rn), g - c * t, g - HAARD * c * t))
    return ds, ud


def en_par(x):
    (s1, s2), ds, a, c = x
    O, C, r, pc, vw, s14 = grund(a)
    ud = []
    for navn, p in rules(a):
        (gl, tl), (gs, ts) = netto(np.nan_to_num(p), r, np.ones(len(C)))
        for rn, g, t in (("begge", gl + gs, tl + ts), ("koeb", gl, tl), ("short", gs, ts)):
            ud.append(((s1 + "/" + s2, navn, rn), g - c * t, g - HAARD * c * t))
    return ds, ud


def tvaers(X, c):
    """Aktier rangeret mod hinanden: køb de k øverste og short de k nederste (eller omvendt)."""
    syms = sorted(X)
    days = np.array(sorted({d for s in syms for d in X[s][0]}))
    A = np.full((len(syms), len(days), 78, 5), np.nan)
    for i, s in enumerate(syms):
        A[i, np.searchsorted(days, X[s][0])] = X[s][1]
    O, C, V = A[..., 0], A[..., 3], A[..., 4]
    pc = np.concatenate([np.full((len(syms), 1), np.nan), C[:, :-1, -1]], 1)
    dr = C[..., -1] / pc - 1
    vol = np.stack([lagm(np.abs(x)[:, None], 14)[:, 0] for x in dr])
    lag = lambda x, n=1: np.concatenate([np.full((len(syms), n), np.nan), x[:, :-n]], 1)
    ud = []
    for t0 in (1, 6, 12, 24, 48):
        nu = C[:, :, t0 - 1]
        cv = np.nansum(V[:, :, :t0], 2)
        rv = cv / np.stack([lagm(x[:, None], 14)[:, 0] for x in cv])
        S = {"gap": O[..., 0] / pc - 1, "fra aabning": nu / O[..., 0] - 1, "fra i gaar": nu / pc - 1, "gaarsdagen": lag(dr), "gaarsdagens aabning-luk": lag(C[..., -1] / O[..., 0] - 1),
             "5 dage": lag(C[..., -1]) / lag(C[..., -1], 6) - 1, "gaarsdagens sidste time": lag(C[..., -1] / C[..., 65] - 1), "volumen x retning": np.where(rv > 0, np.log(rv), np.nan) * np.sign(nu / pc - 1)}
        for sn, s in S.items():
            for sk, z in (("raa", s), ("volstyret", s / vol)):
                z = np.where(np.isnan(O[:, :, t0]) | np.isnan(vol), np.nan, z)
                n = (~np.isnan(z)).sum(0)
                rk = np.argsort(np.argsort(np.where(np.isnan(z), np.inf, z), 0), 0).astype(float)
                for e in (12, 36, 78):
                    if e <= t0 + 5:
                        continue
                    f = (O[:, :, e] if e < 78 else C[..., -1]) / O[:, :, t0] - 1
                    for k in (1, 3, 5, 10):
                        ok = n >= 4 * k
                        hi = np.where((rk >= n - k) & (rk < n), f, 0).sum(0) / k * ok
                        lo = np.where(rk < k, f, 0).sum(0) / k * ok
                        for dn, l, sh in (("med", hi, lo), ("imod", lo, hi)):
                            for rn, g, t in (("begge", (l - sh) / 2, 1), ("koeb", l, 1), ("short", -sh, 1)):
                                ud.append(((sn, sk, "bar %d-%d" % (t0, e), "top %d" % k, dn, rn), np.nan_to_num(g) - 2 * c * t * ok, np.nan_to_num(g) - 2 * HAARD * c * t * ok))
    return days, ud


def en_kryds(x):
    """Marked A bevæger sig meget; handl B samme eller modsatte vej resten af dagen."""
    b, ds, a, c, andre = x
    O, C, r, pc, vw, s14 = grund(a)
    ud = []
    for s, (d2, a2) in andre.items():
        f, i, j = np.intersect1d(ds, d2, return_indices=True)
        O2, C2 = a2[:, :, 0], a2[:, :, 3]
        pc2 = np.r_[np.nan, C2[:-1, -1]]
        for t0 in (1, 6, 24, 48):
            for sn, z in (("fra i gaar", C2[:, t0 - 1] / pc2 - 1), ("fra aabning", C2[:, t0 - 1] / O2[:, 0] - 1)):
                v = lagm(np.abs(z)[:, None], 60)[:, 0]
                for x0 in (.5, 1.5):
                    q = np.zeros(len(ds)); q[i] = np.nan_to_num(np.where(np.abs(z) > x0 * v, np.sign(z), 0))[j]
                    g = C[:, -1] / O[:, t0] - 1
                    for dn, u in (("samme vej", 1), ("modsat", -1)):
                        ud.append(((b, "efter " + s, sn, "bar %d" % t0, x0, dn), u * q * g - 2 * c * np.abs(q), u * q * g - 2 * HAARD * c * np.abs(q)))
    return ds, ud


def vis(navn, R, grupper=(), top=8):
    days = np.array(sorted({d for ds, _ in R for d in ds}))
    y = np.array([date.fromordinal(int(d)).year for d in days])
    A, B = y <= 2020, y >= 2021
    K, N, Hd = [], [], []
    for ds, ud in R:
        ix = np.searchsorted(days, ds)
        for k, n, h in ud:
            for M, v in ((N, n), (Hd, h)):
                z = np.zeros(len(days), np.float32); z[ix] = v; M.append(z)
            K.append(k)
    sr = lambda M, m: np.array([v[m].mean() / max(v[m].std(), 1e-9) for v in M]) * 252 ** .5
    na, nb_, ha, hb = sr(N, A), sr(N, B), sr(Hd, A), sr(Hd, B)
    o = np.argsort(-na)
    print(f"\n== {navn}: {len(K)} varianter. Sharpe>1 i valg {(na > 1).sum()}, i begge {((na > 1) & (nb_ > 1)).sum()}, i begge haard {((ha > 1) & (hb > 1)).sum()}. "
          f"De 1 % bedste i valget: valg {na[o[:len(o) // 100 + 1]].mean():.2f} -> tjek {nb_[o[:len(o) // 100 + 1]].mean():.2f} (haard {hb[o[:len(o) // 100 + 1]].mean():.2f}). Alle: {na.mean():.2f} -> {nb_.mean():.2f}")
    for i in np.argsort(-np.minimum(ha, hb))[:top]:
        print("  Sharpe %.2f / %.2f haard %.2f / %.2f | %.3f%% pr. dag" % (na[i], nb_[i], ha[i], hb[i], 100 * np.mean(N[i])), K[i])
    for titel, f in grupper:
        G = {}
        for i, k in enumerate(K):
            q = f(k)
            if q is not None:
                G.setdefault(q, []).append(i)
        print("  --", titel)
        for q, ix in sorted(G.items(), key=lambda z: -np.mean(ha[z[1]]))[:12]:
            print("     %s: valg %.2f tjek %.2f haard %.2f / %.2f, andel i plus i begge %.0f%% (n%d)" % (q, na[ix].mean(), nb_[ix].mean(), ha[ix].mean(), hb[ix].mean(), 100 * np.mean((ha[ix] > 0) & (hb[ix] > 0)), len(ix)))


def main():
    X, Y = load("etf", AAR), load("store", AAR)
    print({s: len(v[0]) for s, v in X.items()}, len(Y), flush=True)
    with ProcessPoolExecutor() as ex:
        R = list(ex.map(en_stoej, [(s, *X[s], OMK.get(s, AKTIE)[0]) for s in X]))
        idx = ("SPY", "QQQ", "DIA", "IWM", "SMH", "XLK")
        vis("støjbånd", R, [("marked, begge veje", lambda k: k[0] if k[6] == "begge" else None), ("marked, kun køb", lambda k: k[0] if k[6] == "koeb" else None), ("marked, kun short", lambda k: k[0] if k[6] == "short" else None)] + [
            (t, (lambda j: lambda k: k[j] if k[0] in idx and k[6] == "begge" else None)(j)) for t, j in (("indeks: dage i snit", 1), ("indeks: bredde", 2), ("indeks: minutter mellem tjek", 3), ("indeks: udgang", 4), ("indeks: størrelse", 5))])
        par = [("QQQ", "SPY"), ("IWM", "SPY"), ("DIA", "SPY"), ("QQQ", "IWM"), ("QQQ", "DIA"), ("SMH", "QQQ"), ("XLK", "QQQ"), ("XLE", "USO"), ("XLE", "SPY"), ("XLF", "SPY"), ("GLD", "SLV"), ("EWG", "EWU"), ("EWG", "SPY"), ("EWJ", "SPY"), ("TLT", "SPY"), ("FXE", "FXB"), ("FXA", "GLD"), ("GLD", "TLT")]
        jobs = []
        for s1, s2 in par:
            f, i, j = np.intersect1d(X[s1][0], X[s2][0], return_indices=True)
            a1, a2 = X[s1][1][i], X[s2][1][j]
            a = np.empty_like(a1)
            a[..., 0], a[..., 3] = a1[..., 0] / a2[..., 0], a1[..., 3] / a2[..., 3]
            a[..., 1], a[..., 2], a[..., 4] = np.maximum(a[..., 0], a[..., 3]), np.minimum(a[..., 0], a[..., 3]), 1 + a1[..., 4]
            jobs.append(((s1, s2), f, a, OMK.get(s1, AKTIE)[0] + OMK.get(s2, AKTIE)[0]))
        vis("par", list(ex.map(en_par, jobs)), [("regel", lambda k: k[1:])])
        vis("signal fra andet marked", list(ex.map(en_kryds, [(s, *X[s], OMK.get(s, AKTIE)[0], {q: X[q] for q in X if q != s}) for s in X])), [("signal", lambda k: k[2:])])
    vis("aktier mod hinanden", [tvaers(Y, AKTIE[0])], [("signal", lambda k: (k[0], k[4], k[5])), ("tid", lambda k: (k[2], k[4]) if k[5] == "begge" else None)], 14)


if __name__ == "__main__":
    main()
