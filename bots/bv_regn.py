"""Runde 41: glemte bud og dybe bud på Bitvavo og Kraken med børsens egne gebyrer pr. par. Samme regnestykker som på Revolut X (revx_udgang.konto3 og revx_dybe2.dybe2), men maker og taker er nu lister pr. par.
SET=set (hver anden dag, valget må se), laast (de andre, én gang) eller alle. KUN="navn;navn" regner kun de nævnte udgaver. Kun samlede tal."""
import os
import pickle
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numba as nb
import numpy as np
from . import revolutx as rx
from .revx_streng import SAG
from .revx_udgang import klar, kol

MAPPE, GROV, BOERS, MIN = "revxdata", .005, os.environ.get("BOERS", "bitvavo"), 5.5      # mindste handel er 5 euro
GEBYR = {"bitvavo": {"EUR": (.0015, .0025), "USD": (.0005, .0005)}, "kraken": {"EUR": (.003, .006), "USD": (.003, .006)}}[BOERS]      # Kraken: trin 2 (over 2.500 USD på 30 dage)
GRP = ("alle", "EUR", "USD"); G_X, G_Y = (.004, .006, .01, .015, .02), (-.001, 9.)
UDG = {f"glemt {g} x{100 * x:g} y{'nej' if y > 1 else 'ja'}": ("glemt", g, x, y) for g in GRP for x in G_X for y in G_Y} | {f"dybt {g} N{n} d{100 * d:g} hl{h:g}": ("dybt", g, n, d, h) for g in GRP for n in (5, 10) for d in (.01, .015, .02, .03, .04) for h in (6., 24.)}


@nb.njit(cache=True)
def konto4(t1, w1, p1, q1, t2, w2, p2, q2, s2, t3, w3, p3, q3, M, H, kt, K, x, hv, c2, T, y, andel, lat, maker, glid, taker, start=108000, slut=rx.TRIN - 610):
    """Som konto2 uden snupperi, men med salg til andres købsbud (t3..: hver gang nogen solgte til et bud, hvert prisniveau for sig), når buddet er mindst y over Binance. y = 9 slår det fra."""
    P = M.shape[0]; ejer, siden, salg, liste = np.zeros(P), np.zeros(P), np.zeros(P), np.zeros(P, np.int64)
    penge, n, L, i, k, l = K, 0, 0, 0, 0, 0; V = np.zeros(3); res = np.zeros(P)
    while i < len(t1) and t1[i] * 10 < start: i += 1
    while k < len(t2) and t2[k] * 10 < start: k += 1
    while l < len(t3) and t3[l] * 10 < start: l += 1
    for g in range(start, slut + 1):
        for z in range(L - 1, -1, -1):
            j = liste[z]; m = M[j, g - lat]; h = H[j, (g - lat) // 10]
            if g - siden[j] > T * 10 or g == slut:
                v = ejer[j] * M[j, g] * (1 - max(H[j, g // 10], .0005) - taker[j]); V[2] += v; penge += v; res[j] += v; ejer[j] = salg[j] = 0.
            else:
                a = m * (1 + (max(c2 * h, .0002) if g - siden[j] < T * 5 else 0.))
                if g - siden[j] >= lat and (salg[j] <= 0 or salg[j] < a * .9997 or salg[j] > a * 1.0006):
                    salg[j] = np.ceil(a / kt[j] - 1e-9) * kt[j] if kt[j] > 0 else a
            if ejer[j] <= 0:
                L -= 1; liste[z] = liste[L]
        while i < len(t1) and t1[i] * 10 < g + 1:
            j = w1[i]; kr = p1[i] * (1 + x)
            if g // 10 < rx.S - 3600 and M[j, g - lat - 1] > kr and M[j, g - lat - hv] > kr and H[j, (g - lat) // 10] > 0:
                v = min(penge / (1 + taker[j]), andel * K - ejer[j] * p1[i], q1[i] * p1[i])
                if v > MIN:
                    if ejer[j] <= 0:
                        siden[j] = g; liste[L] = j; L += 1
                    ejer[j] += v / (p1[i] * (1 + glid)); penge -= v * (1 + taker[j]); res[j] -= v * (1 + taker[j]); n += 1
            i += 1
        while k < len(t2) and t2[k] * 10 < g + 1:
            j = w2[k]
            if s2[k] > 0 and ejer[j] > 0 and salg[j] > 0 and p2[k] > salg[j] * (1 + 2e-5):
                v = min(ejer[j], q2[k]); ejer[j] -= v; V[0] += v * salg[j]; penge += v * salg[j] * (1 - maker[j]); res[j] += v * salg[j] * (1 - maker[j])
                if ejer[j] * salg[j] < .05:
                    penge += ejer[j] * salg[j] * .99; res[j] += ejer[j] * salg[j] * .99; ejer[j] = salg[j] = 0.
                    for z in range(L):
                        if liste[z] == j:
                            L -= 1; liste[z] = liste[L]; break
            k += 1
        while l < len(t3) and t3[l] * 10 < g + 1:
            j = w3[l]
            if y < 1 and ejer[j] > 0 and g - siden[j] >= lat and p3[l] > M[j, g - lat - 1] * (1 + y) and p3[l] > M[j, g - lat - hv] * (1 + y):
                v = min(ejer[j], q3[l]); ejer[j] -= v; e = v * p3[l] * (1 - glid) * (1 - taker[j]); V[1] += v * p3[l]; penge += e; res[j] += e
                if ejer[j] * p3[l] < .05:
                    penge += ejer[j] * p3[l] * .99; res[j] += ejer[j] * p3[l] * .99; ejer[j] = salg[j] = 0.
                    for z in range(L):
                        if liste[z] == j:
                            L -= 1; liste[z] = liste[L]; break
            l += 1
    return penge, n, V, res


@nb.njit(cache=True)
def dybe3(t2, w2, p2, q2, s2, t3, w3, p3, q3, med, maa, M, H, bs, kt, K, N, d, c, hl, c2, T, y, latb, lat, maker, glid, taker, start=108000, slut=rx.TRIN - 610, a0=.0002):
    """med[l]: når andre os ved dette salg (konkurrenter)? maa[j, minut]: må vi have et bud?"""
    P = M.shape[0]; stk = K / N; ejer, siden, salg, brugt, bud, bundet, vent, sidste, sidst_t = np.zeros(P), np.zeros(P), np.zeros(P), np.zeros(P), np.zeros(P), np.zeros(P), np.zeros(P), np.zeros(P), np.full(P, -1e9)
    penge, n, k, l = K, 0, 0, 0; res = np.zeros(P); V = np.zeros(9); score = np.zeros(P); valgt = np.zeros(P, np.bool_); fald = .5 ** (1 / (60 * hl)) if hl > 0 else 1.
    while k < len(t2) and t2[k] * 10 < start: k += 1
    while l < len(t3) and t3[l] * 10 < start:
        j = w3[l]; g = int(t3[l] * 10)
        if p3[l] < M[j, max(g - latb, 0)] * (1 - d) and M[j, max(g - latb, 0)] > 0: score[j] += 1.
        sidste[j] = p3[l]; sidst_t[j] = g; l += 1
    for g in range(start, slut + 1):
        nu = g // 10; mi = nu // 60 - 1
        if g % 600 == 0:                                                              # hvert minut: hvilke par må have et bud?
            score *= fald; valgt[:] = False; m2 = 0
            if hl > 0:
                for z in np.argsort(-score):
                    if maa[z, mi] and score[z] > .05 and m2 < N: valgt[z] = True; m2 += 1
            for z in range(P):
                if maa[z, mi] and not valgt[z] and m2 < N: valgt[z] = True; m2 += 1
        vig, hvem, saelg = 0., -1, False; ib = 0.
        for j in range(P):
            ib += bundet[j]
        for j in range(P):
            if not (valgt[j] or bundet[j] > 0 or ejer[j] > 0): continue
            m = M[j, g - latb]; h = H[j, (g - latb) // 10]
            if ejer[j] > 0 and (g - siden[j] > T * 10 or g == slut):
                x = M[j, g] * (1 - max(H[j, nu], .0005))
                if g - sidst_t[j] < 18000: x = min(x, sidste[j])
                v = ejer[j] * x * (1 - taker[j]); V[2] += v; penge += v; res[j] += v; ejer[j] = salg[j] = brugt[j] = 0.
            ok = valgt[j] and h > 0 and nu < rx.S - 3600 and stk - brugt[j] > .2 * stk; z = 0.
            if ok:
                b = m * (1 - max(d, c * h))
                if bundet[j] <= 0: z = 1. if g >= vent[j] and penge - ib > .2 * stk else 0.
                elif bud[j] > b * 1.0005: z = 2. + 1e3 * (bud[j] / b - 1)
                elif bud[j] < b * .999: z = .5
            elif bundet[j] > 0: z = 1.5
            if z > vig: vig, hvem, saelg = z, j, False
            if ejer[j] > 0:
                a = M[j, g - lat] * (1 + (max(c2 * H[j, (g - lat) // 10], a0) if g - siden[j] < T * 5 else 0.)); z = 0.
                if salg[j] <= 0: z = 1.6 if g >= siden[j] + lat else 0.
                elif salg[j] < a * .9997: z = 1.9 + 1e3 * (a / salg[j] - 1)
                elif salg[j] > a * 1.0006: z = .9
                if z > vig: vig, hvem, saelg = z, j, True
        if hvem >= 0:
            j = hvem; V[4] += 1
            if saelg:
                a = M[j, g - lat] * (1 + (max(c2 * H[j, (g - lat) // 10], a0) if g - siden[j] < T * 5 else 0.)); V[5] += salg[j] <= 0; salg[j] = np.ceil(a / kt[j] - 1e-9) * kt[j] if kt[j] > 0 else a
            else:
                h = H[j, (g - latb) // 10]; ib -= bundet[j]; ny_ = bundet[j] <= 0; bundet[j] = bud[j] = 0.
                if valgt[j] and h > 0 and nu < rx.S - 3600:
                    b = M[j, g - latb] * (1 - max(d, c * h)); b = np.floor(b / kt[j] + 1e-9) * kt[j] if kt[j] > 0 else b; v = min((penge - ib) / (1 + maker[j]), stk - brugt[j])
                    if v > .2 * stk and b > 0: bundet[j] = v; bud[j] = b; V[5] += ny_
        for j in range(P):                                                            # kursen er faldet under vores bud: andre tager det altid
            if bundet[j] > 0 and bud[j] > M[j, g] * (1 + bs[j] / 2 + .0011):
                if ejer[j] <= 0: siden[j] = g
                v = bundet[j]; ejer[j] += v / bud[j]; brugt[j] += v; penge -= v * (1 + maker[j]); res[j] -= v * (1 + maker[j]); bundet[j] = 0.; vent[j] = g + latb; n += 1; V[6] += 1; V[7] += v * (1 - M[j, g] / bud[j])
        while k < len(t2) and t2[k] * 10 < g + 1:
            j = w2[k]
            if s2[k] > 0 and ejer[j] > 0 and salg[j] > 0 and p2[k] > salg[j] * (1 + 2e-5):
                v = min(ejer[j], q2[k]); ejer[j] -= v; V[0] += v * salg[j]; penge += v * salg[j] * (1 - maker[j]); res[j] += v * salg[j] * (1 - maker[j])
                if ejer[j] * salg[j] < .02: penge += ejer[j] * salg[j] * .99; res[j] += ejer[j] * salg[j] * .99; ejer[j] = salg[j] = brugt[j] = 0.
            k += 1
        while l < len(t3) and t3[l] * 10 < g + 1:
            j = w3[l]; sidste[j] = p3[l]; sidst_t[j] = g; m = M[j, g - latb]
            if m > 0 and p3[l] < m * (1 - d): score[j] += 1.
            if med[l]:
                if bundet[j] > 0 and p3[l] < bud[j] * (1 - 2e-5) and min(bundet[j], q3[l] * bud[j]) > MIN:
                    v = min(bundet[j], q3[l] * bud[j])
                    if ejer[j] <= 0: siden[j] = g
                    ejer[j] += v / bud[j]; brugt[j] += v; penge -= v * (1 + maker[j]); res[j] -= v * (1 + maker[j]); bundet[j] -= v; n += 1; V[3] += v; V[8] += v * (M[j, min(g + 600, slut)] / bud[j] - 1); vent[j] = g + latb
                    if bundet[j] < .02: bundet[j] = 0.
                elif ejer[j] > 0 and y < 1 and g - siden[j] >= lat and p3[l] > max(M[j, g - lat - 1], M[j, g - lat - 10]) * (1 + y):
                    v = min(ejer[j], q3[l]); ejer[j] -= v; e = v * p3[l] * (1 - glid) * (1 - taker[j]); V[1] += v * p3[l]; penge += e; res[j] += e
                    if ejer[j] * p3[l] < .02: penge += ejer[j] * p3[l] * .99; res[j] += ejer[j] * p3[l] * .99; ejer[j] = salg[j] = brugt[j] = 0.
            l += 1
    return penge, n, V, res


def en(a):
    dag, udg = a
    r, q, X, M, bs, sp, kt, moent = klar(dag); fr = int(dag.replace("-", "")); H = pickle.load(open(f"{MAPPE}/{dag}.pkl", "rb")); B = pickle.load(open(f"{MAPPE}/m{dag}.pkl", "rb")); H2, Vd, B2, par = pickle.load(open(f"{MAPPE}/v{dag}.pkl", "rb"))
    navne = [s for s, x in {**H2, **H}.items() if s.split("/")[0] in {**B2, **B} and len(x) >= 20]; assert len(navne) == len(moent); top = np.array([s in H for s in navne]); rk = {s: i for i, s in enumerate(H)}
    ordn = np.argsort([rk.get(s, 999) for s in navne], kind="stable"); om = np.argsort(ordn); M, sp, bs, kt, moent, top = M[ordn], sp[ordn], bs[ordn], kt[ordn], moent[ordn], top[ordn]; X, q, r = X.copy(), q.copy(), r.copy(); X[:, 4] = om[X[:, 4].astype(int)]; q[:, 3] = om[q[:, 3].astype(int)]; r[:, 3] = om[r[:, 3].astype(int)]
    val = np.array([navne[i].split("/")[1] for i in ordn]); W = np.array([Vd.get(m, np.zeros(1440, np.float32)) for m in moent]) >= .15; fin = (bs <= GROV)[:, None]; T1 = np.repeat(top[:, None], 1440, 1); r = r[bs[r[:, 3].astype(int)] <= GROV]; mk, tk = (np.array([GEBYR[v][i] for v in val]) for i in (0, 1)); ud = {}
    for sag, (andre, lat, hv, _, glid) in SAG.items():
        D = []
        for k in range(2 if andre else 1): gg = np.random.default_rng(fr * 10 + k); D.append((X[gg.random(len(X)) >= andre], gg.random(len(q)) >= andre))
        for navn, e in udg.items():
            g = np.ones(len(val), bool) if e[1] == "alle" else val == e[1]
            for K in (145., 725.) if os.environ.get("KUN") else (145.,):
                if e[0] == "glemt": R = kol(r[g[r[:, 3].astype(int)]]); w = [konto4(*R, *kol(a), a[:, 3].copy(), *kol(q[b]), M, sp, kt, K, e[2], hv, .8, 14400, e[3], .25, lat, mk, glid, tk) for a, b in D]
                else: maa = (T1 | W) & fin & g[:, None]; w = [dybe3(*kol(a), a[:, 3].copy(), *kol(q), b, maa, M, sp, bs, kt, K, e[2], e[3], 0., e[4], .8, 14400, -.001, lat, lat, mk, glid, tk) for a, b in D]
                bm = defaultdict(float)
                for j, v in enumerate(np.mean([z[3] for z in w], 0) / K): bm[moent[j]] += 100 * v
                ud[navn, K, sag] = (100 * (np.mean([z[0] for z in w]) / K - 1), np.mean([z[1] for z in w]), dict(bm))
    return dag, ud, (len(val), int((val == "USD").sum()))


def main():
    alle = sorted(x[1:-4] for x in os.listdir(MAPPE) if x.startswith("m2") and os.path.exists(f"{MAPPE}/v{x[1:-4]}.pkl")); S = os.environ.get("SET", "set"); dage = alle if S == "alle" else [d for i, d in enumerate(alle) if (i % 2 == 0) == (S == "set")]; udg = {k: UDG[k] for k in (os.environ["KUN"].split(";") if os.environ.get("KUN") else UDG)}; t0 = time.time()
    with ProcessPoolExecutor(4) as ex: L = [*ex.map(en, [(d, udg) for d in dage])]
    R = {d: u for d, u, _ in L}; print("BR", BOERS, S, len(dage), "dage", " ".join(dage), "|", len(udg), "udgaver | par pr. dag %.0f, heraf dollar/USDC %.0f | sek. %.0f" % (*np.mean([n for *_, n in L], 0), time.time() - t0), flush=True); snit = lambda n, K, s: float(np.mean([R[d][n, K, s][0] for d in dage]))
    def vis(m, n, K):
        for s in SAG:
            a = np.array([R[d][n, K, s][0] for d in dage]); bm = defaultdict(float)
            for d in dage:
                for x, v in R[d][n, K, s][2].items(): bm[x] += v / len(dage)
            b = sorted(bm.items(), key=lambda z: -z[1]); print("BR %-7s %-24s %3.0f %-10s %+.2f%%/dag (%d af %d i plus, værste %+.1f, median %+.2f), %.0f handler | uden de 3/5 bedste mønter %+.2f/%+.2f | bedst %s | dage %s" % (m, n, K, s, a.mean(), (a > 0).sum(), len(a), a.min(), np.median(a), np.mean([R[d][n, K, s][1] for d in dage]), a.mean() - sum(z[1] for z in b[:3]), a.mean() - sum(z[1] for z in b[:5]), " ".join("%s %+.2f" % z for z in b[:4]), " ".join("%+.1f" % z for z in a)), flush=True)
    if os.environ.get("KUN"): [vis(S, n, K) for n in udg for K in (145., 725.)]; return
    for art in ("glemt", "dybt"):
        for g in GRP:
            N = sorted((n for n in udg if udg[n][:2] == (art, g)), key=lambda n: -snit(n, 145., "hårdt"))
            for n in N[:2]: vis("valgt", n, 145.)
            for n in N: print("BR alt %-24s som regnet %+.2f mellem %+.2f hårdt %+.2f" % (n, *(snit(n, 145., s) for s in SAG)))


if __name__ == "__main__":
    main()
