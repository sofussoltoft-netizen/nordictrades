"""Runde 48, del 5: faste ordrer x % fra Binances kurs på Krakens futures, regnet som en rigtig konto.
N mønter ad gangen får et købsbud under og et salgsbud over kursen. Mønterne vælges efter, hvor ofte nogen lige har handlet skødesløst dér (hvert tilfælde tæller halvt efter HL timer; dagen før tæller med).
En ordre er kun ramt af en rigtig handel forbi prisen, og kun for beløbet forbi. Ud til den rigtige pris for 1.000 dollar, så snart ordrebogen er normal igen, ellers efter T minutter. Alt lukkes samme dag.
Tre regnemåder: 0 som regnet (3 s bagud), 1 mellem (10 s bagud, handlen skal gå 0,1 % forbi, halvt beløb), 2 hårdt (30 s bagud, 0,2 % forbi, halvt beløb, 0,1 % dårligere udgang). Kun samlede tal."""
import glob
import itertools
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor

import numba as nb
import numpy as np

from .kraken_hdl import forhold

MAADE = ((1, 2e-4, 1., 0.), (3, 5e-4, .5, 0.), (10, 1e-3, .5, 5e-4)) if os.environ.get("HURTIG") else ((3, 2e-4, 1., 0.), (10, 1e-3, .5, 0.), (30, 2e-3, .5, 1e-3)); FAST, MARKED = 2e-4, 5e-4


@nb.njit(cache=True)
def konto(T, C, SD, YD, A, Z, P, Q, MK, FT, FC, FD, b, r, bid, ask, s60, uro, x, N, hl, tmax, z, smax, umax, sider, y, K, G, L, forbi, del_, glid, start=3600, slut=85800):
    """returnerer (gevinst i dollar pr. mønt, antal ramt, handlet beløb, sum af gevinst i %, antal i plus)"""
    M = b.shape[0]; score = np.zeros(M); sidst = 0.; pos = np.zeros(M); ind = np.zeros(M); inds = np.zeros(M); gev = np.zeros(M); aktiv = np.zeros(M, nb.boolean); n = 0; oms = 0.; sp = 0.; pl = 0; ord_ = K * G / N; hl *= 3600.; naeste = 0; minut = start // 60
    for i in range(len(FT)):                                     # dagen før
        if FD[i] >= x: score[FC[i]] += 2. ** (-(0. - FT[i]) / hl)
    e = 0; E = len(T)
    while True:
        t = T[e] if e < E else 86400.
        # hvert minut: udgange og valg af mønter
        while minut * 60 <= t and minut * 60 <= slut:
            s = minut * 60
            for m in range(M):
                if pos[m] == 0: continue
                u = min(minut + 3, 1439); g = bid[m, u] if pos[m] > 0 else ask[m, u]; sd = 1. if pos[m] > 0 else -1.; alder = s - inds[m]
                if alder < 60: continue
                fair = b[m, s - 1] * r[m, minut]; tving = alder >= tmax * 60 or s >= slut
                if not g > 0:
                    if not s >= slut: continue
                    g = fair * (1 - sd * .03)
                if tving or sd * (g / fair - 1) >= -z:
                    g *= 1 - sd * glid; v = abs(pos[m]) * ind[m]; ge = sd * pos[m] * sd * (g - ind[m]) - abs(pos[m]) * g * MARKED - v * FAST
                    gev[m] += ge; n += 1; oms += v; sp += ge / v; pl += ge > 0; pos[m] = 0.
            if s >= naeste:
                naeste = s + 300; sc = np.where((s60[:, minut] <= smax) & (uro[:, minut] <= umax) & np.isfinite(r[:, minut]), score, -1.); aktiv[:] = False; ii = np.argsort(-sc)
                for k in range(min(N, M)):
                    if sc[ii[k]] > 0: aktiv[ii[k]] = True
            minut += 1
        if e >= E or t >= slut: break
        m = C[e]; s = int(t); f = 2. ** (-(t - sidst) / hl); sidst = t
        for k in range(M): score[k] *= f
        sd = -SD[e]                                               # 1: nogen solgte
        if s >= start and aktiv[m] and pos[m] == 0 and (sider == 0 or sider == sd):
            brugt = 0
            for k in range(M): brugt += pos[k] != 0
            q = b[m, s - L - 1] * r[m, (s - L) // 60]; o = q * (1 - sd * x)
            if brugt < N and o > 0 and sd * (1 - YD[e] / o) > forbi:
                v = 0.
                for k in range(A[e], Z[e]):
                    if sd * (o - P[k]) > 0: v += P[k] * Q[k]
                v = min(ord_, v * del_)
                if v >= 5: pos[m] = sd * v / o; ind[m] = o; inds[m] = t
        if y < 1 and pos[m] * SD[e] > 0 and t - inds[m] > L:       # fast ordre ud: nogen købte (solgte) forbi vores pris
            q = b[m, s - L - 1] * r[m, (s - L) // 60] * (1 + SD[e] * y)
            if q > 0 and SD[e] * (YD[e] / q - 1) > forbi:
                v = 0.
                for k in range(A[e], Z[e]):
                    if SD[e] * (P[k] - q) > 0: v += Q[k]
                if v * del_ >= abs(pos[m]):
                    v = abs(pos[m]) * ind[m]; ge = pos[m] * (q - ind[m]) - abs(pos[m]) * q * FAST - v * FAST; gev[m] += ge; n += 1; oms += v; sp += ge / v; pl += ge > 0; pos[m] = 0.
        d = sd * (1 - YD[e] / MK[e])
        if d >= x: score[m] += 1.
        e += 1
    return gev, n, oms, sp, pl


def dag_ind(dag):
    D = pickle.load(open(f"revxdata/handler_{dag}.pkl", "rb")); BO = pickle.load(open(f"revxdata/minut_{dag}.pkl", "rb")); ff = f"revxdata/foer_{dag}.pkl"; F = pickle.load(open(ff, "rb")) if os.path.exists(ff) else {}
    S = sorted(D); R = [forhold(D[m][1], BO[m][0]) for m in S]; b = np.array([D[m][1] for m in S], np.float64); r, s60, uro = (np.array([q[i] for q in R]) for i in range(3))
    ev = []; P, Q = [], []; n0 = 0
    for j, m in enumerate(S):
        K = D[m][0]; i = np.r_[0, np.flatnonzero(np.diff(K[:, 5]) != 0) + 1, len(K)]; a, z = i[:-1], i[1:]; sd = K[a, 4]; mi, ma = np.minimum.reduceat(K[:, 1], a), np.maximum.reduceat(K[:, 1], a)
        ev.append(np.c_[K[a, 0] / 1000, np.full(len(a), j), sd, np.where(sd < 0, mi, ma), a + n0, z + n0, K[a, 3]]); P.append(K[:, 1]); Q.append(K[:, 2]); n0 += len(K)
    ev = np.concatenate(ev); ev = ev[np.argsort(ev[:, 0], kind="stable")]; fo = []
    for j, m in enumerate(S):
        K = F.get(m)
        if K is None or not len(K): continue
        i = np.r_[0, np.flatnonzero(np.diff(K[:, 5]) != 0) + 1, len(K)]; a = i[:-1]; sd = K[a, 4]; yd = np.where(sd < 0, np.minimum.reduceat(K[:, 1], a), np.maximum.reduceat(K[:, 1], a)); d = -sd * (1 - yd / K[a, 3]); ok = d >= .005; fo.append(np.c_[K[a, 0][ok] / 1000 - 86400, np.full(ok.sum(), j), d[ok]])
    fo = np.concatenate(fo) if fo else np.zeros((0, 3)); bo = np.array([BO[m][0] for m in S]); I = lambda q: q.astype(np.int64)
    return S, (ev[:, 0], I(ev[:, 1]), ev[:, 2], ev[:, 3], I(ev[:, 4]), I(ev[:, 5]), np.concatenate(P), np.concatenate(Q), ev[:, 6], fo[:, 0], I(fo[:, 1]), fo[:, 2], b, r, bo[:, :, 2], bo[:, :, 3], s60, uro)


DYBT = [(x, N, hl, t, z, s, u, 0, 9.) for x, N, hl, t, z, (s, u) in itertools.product((.0075, .01, .015, .02), (5, 10, 20), (6., 24.), (15., 60., 240.), (.003, 9.), ((1.5, .4), (.7, .4), (.4, .4)))]      # ud til markedsprisen
TAET = [(x, N, 6., t, -9., s, u, 0, y) for x, N, t, (s, u), y in itertools.product((.002, .003, .005, .0075, .01, .015), (5, 15), (30., 240.), ((1.5, .4), (.4, .4), (.2, .15)), (0., .001, .002, .004))]      # ud med en fast ordre, markedet efter t minutter
UDG = {"dybt": DYBT, "taet": TAET}[os.environ.get("GITTER", "dybt")]


def koer(a):
    dag, liste, Ks, G = a; S, X = dag_ind(dag); ud = {}
    for v in liste:
        x, N, hl, t, z, s, u, sd, y = v
        for K in Ks:
            for i, (L, fb, dl, gl) in enumerate(MAADE): g, n, oms, sp, pl = konto(*X, x, N, hl, t, z, s, u, sd, y, K, G, L, fb, dl, gl); ud[v, K, i] = (100 * g.sum() / K, n, oms / K, sp, pl, {S[j]: 100 * g[j] / K for j in np.flatnonzero(g)})
    return dag, ud


def main():
    t0 = time.time(); G = float(os.environ.get("GEARING", "1")); dage = sorted(f[-14:-4] for f in glob.glob("revxdata/handler_*.pkl")); Ks = tuple(float(k) for k in os.environ.get("KS", "145").split(",")); liste = UDG
    if os.environ.get("KUN"): liste = [eval(q) for q in os.environ["KUN"].split(";")]
    with ProcessPoolExecutor(4) as ex: R = dict(ex.map(koer, [(d, liste, Ks, G) for d in dage]))
    navne = ("som regnet", "mellem", "hårdt"); print("KK", len(dage), "dage", dage[0], "til", dage[-1], "| udgaver", len(liste), "| gearing", G, "| sek", round(time.time() - t0), flush=True)
    M = {(v, K, i): np.array([R[d][v, K, i][0] for d in dage]) for v in liste for K in Ks for i in range(3)}
    for i in range(3): q = np.array([M[v, 145., i].mean() for v in liste]); print("KK alle udgaver, 1.000 kr,", navne[i], ": i plus %.0f%%, over 0,16 %%/dag %.0f%%, median %+.2f, bedst %+.2f" % (100 * (q > 0).mean(), 100 * (q > .16).mean(), np.median(q), q.max()))
    for k, navn in enumerate(("x", "N", "hl", "tmax", "z", "smax", "umax", "sider", "y")): print("KK pr.", navn, {w: " / ".join("%+.2f" % np.mean([M[v, 145., i].mean() for v in liste if v[k] == w]) for i in range(3)) for w in sorted({v[k] for v in liste})})
    top = sorted(liste, key=lambda v: -M[v, 145., 2].mean())[:12] if len(liste) > 12 else liste
    for v in top:
        for K in Ks:
            for i in range(3):
                d = M[v, K, i]; mo = {}
                for q in dage:
                    for m, g in R[q][v, K, i][5].items(): mo[m] = mo.get(m, 0) + g / len(dage)
                bed = sorted(mo.items(), key=lambda w: -w[1]); n = np.array([R[q][v, K, i][1] for q in dage]); sp = sum(R[q][v, K, i][3] for q in dage); pl = sum(R[q][v, K, i][4] for q in dage)
                print("KK", "x%.2f%% N%d hl%d T%d z%.1f spread%.1f uro%.2f s%d y%.1f" % (100 * v[0], v[1], v[2], v[3], 100 * v[4], v[5], v[6], v[7], 100 * v[8]), "%4d" % K, "%-10s" % navne[i], "%+.2f%%/dag (%d af %d i plus, værst %+.1f, median %+.2f)" % (d.mean(), (d > 0).sum(), len(d), d.min(), np.median(d)), "%.0f handler/dag, snit %+.2f%%, i plus %.0f%%" % (n.mean(), 100 * sp / max(1, n.sum()), 100 * pl / max(1, n.sum())), "| uden 3/5 bedste mønter %+.2f/%+.2f" % (d.mean() - sum(w[1] for w in bed[:3]), d.mean() - sum(w[1] for w in bed[:5])), "| bedst", " ".join("%s %+.2f" % w for w in bed[:4]), "| dårligst", " ".join("%s %+.2f" % w for w in bed[-2:]), "| dage", " ".join("%+.1f" % w for w in d), flush=True)
    print("KK færdig", round(time.time() - t0))


if __name__ == "__main__":
    main()
