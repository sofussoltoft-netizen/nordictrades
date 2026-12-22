"""Runde 36: dybe købsbud på Revolut X. Når nogen sælger et stort beløb til markedspris i en lille mønt, æder ordren sig ned gennem buddene, op til Revolut X' grænse på 5 %.
Et fast købsbud 1-4 % under Binances kurs bliver kun ramt i de øjeblikke (0 % i gebyr), og mønten sælges igen til den normale kurs. Buddene flyttes med kursen (det tæller ikke med i Revolut X' daglige grænse for ordrer).
1) Hvor meget er der at hente? 2) En konto med pengene delt ligeligt mellem de 56 mest handlede par. Kun de 24 dage, valget må se. Kun samlede tal."""
import os
import pickle
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numba as nb
import numpy as np
from . import revolutx as rx
from .revx_streng import SAG
from .revx_uden import periode
from .revx_udgang import klar, kol

MAPPE = "revxdata"; GROV = .005; DYB = (.005, .0075, .01, .015, .02, .03, .04); BRED = (0., 2., 3.); UD = {"begge": (.8, 14400, -.001), "midten": (0., 7200, -.001), "midten uden bud": (0., 7200, 9.)}; HVEM = ("top", "alle")


@nb.njit(cache=True)
def dybe(t2, w2, p2, q2, s2, t3, w3, p3, q3, maa, M, H, kt, K, stk, d, c, bl, c2, T, y, lat, maker, glid, taker=.0009, start=108000, slut=rx.TRIN - 610):
    """t2..: alle ordrer, til vores faste salg. t3..: hver gang nogen solgte, hvert prisniveau for sig: rammer de vores bud? maa[l]: må vi have et bud i det par på det tidspunkt? bl: så gammelt er vores bud (0,1 s)."""
    P = M.shape[0]; ejer, siden, salg, brugt, liste = np.zeros(P), np.zeros(P), np.zeros(P), np.zeros(P), np.zeros(P, np.int64)
    penge, n, L, k, l = K, 0, 0, 0, 0; res = np.zeros(P); V = np.zeros(4)
    while k < len(t2) and t2[k] * 10 < start: k += 1
    while l < len(t3) and t3[l] * 10 < start: l += 1
    for g in range(start, slut + 1):
        for z in range(L - 1, -1, -1):
            j = liste[z]; m = M[j, g - lat]; h = H[j, (g - lat) // 10]
            if g - siden[j] > T * 10 or g == slut:
                v = ejer[j] * M[j, g] * (1 - max(H[j, g // 10], .0005) - taker); V[2] += v; penge += v; res[j] += v; ejer[j] = salg[j] = brugt[j] = 0.
            else:
                a = m * (1 + (max(c2 * h, .0002) if g - siden[j] < T * 5 else 0.))
                if g - siden[j] >= lat and (salg[j] <= 0 or salg[j] < a * .9997 or salg[j] > a * 1.0006):
                    salg[j] = np.ceil(a / kt[j] - 1e-9) * kt[j] if kt[j] > 0 else a
            if ejer[j] <= 0:
                L -= 1; liste[z] = liste[L]
        while k < len(t2) and t2[k] * 10 < g + 1:
            j = w2[k]
            if s2[k] > 0 and ejer[j] > 0 and salg[j] > 0 and p2[k] > salg[j] * (1 + 2e-5):
                v = min(ejer[j], q2[k]); ejer[j] -= v; V[0] += v * salg[j]; penge += v * salg[j] * (1 - maker); res[j] += v * salg[j] * (1 - maker)
                if ejer[j] * salg[j] < .05:
                    penge += ejer[j] * salg[j] * .99; res[j] += ejer[j] * salg[j] * .99; ejer[j] = salg[j] = brugt[j] = 0.
                    for z in range(L):
                        if liste[z] == j:
                            L -= 1; liste[z] = liste[L]; break
            k += 1
        while l < len(t3) and t3[l] * 10 < g + 1:
            j = w3[l]; h = H[j, (g - bl) // 10]; fri = 0.
            if ejer[j] > 0 and y < 1 and g - siden[j] >= lat and p3[l] > max(M[j, g - lat - 1], M[j, g - lat - 10]) * (1 + y):
                fri = min(ejer[j], q3[l]); ejer[j] -= fri; e = fri * p3[l] * (1 - glid) * (1 - taker); V[1] += fri * p3[l]; penge += e; res[j] += e
                if ejer[j] * p3[l] < .05:
                    penge += ejer[j] * p3[l] * .99; res[j] += ejer[j] * p3[l] * .99; ejer[j] = salg[j] = brugt[j] = 0.
                    for z in range(L):
                        if liste[z] == j:
                            L -= 1; liste[z] = liste[L]; break
            elif maa[l] and h > 0 and g // 10 < rx.S - 3600:
                b = M[j, g - bl] * (1 - max(d, c * h))
                if kt[j] > 0: b = np.floor(b / kt[j] + 1e-9) * kt[j]
                if p3[l] < b * (1 - 1e-6):
                    v = min(penge, stk - brugt[j], q3[l] * b)
                    if v > .2:
                        if ejer[j] <= 0:
                            siden[j] = g; liste[L] = j; L += 1
                        ejer[j] += v / b; brugt[j] += v; penge -= v; res[j] -= v; n += 1; V[3] += v * (M[j, min(g + 600, slut)] / b - 1)
            l += 1
    return penge, n, V, res


def en(dag):
    r, q, X, M, bs, sp, kt, moent = klar(dag); fr = int(dag.replace("-", "")); H = pickle.load(open(f"{MAPPE}/{dag}.pkl", "rb")); B = pickle.load(open(f"{MAPPE}/m{dag}.pkl", "rb")); H2, V, B2, par = pickle.load(open(f"{MAPPE}/v{dag}.pkl", "rb"))
    navne = [s for s, x in {**H2, **H}.items() if s.split("/")[0] in {**B2, **B} and len(x) >= 20]; assert len(navne) == len(moent); er_top = np.array([s in H for s in navne])
    W = np.array([V.get(m, np.zeros(1440, np.float32)) for m in moent]); j = q[:, 3].astype(int); g = (q[:, 0] * 10).astype(int); vild = W[j, np.maximum(q[:, 0].astype(int) // 60 - 1, 0)] >= .15; fin = bs[j] <= GROV; maa = {"top": fin & er_top[j], "alle": fin & (er_top[j] | vild)}; ud = {}; tid = (g > 108000) & (g < 864000 - 36000)
    # 1) hvor dybt solgte andre?
    pris, usd = q[:, 1], q[:, 1] * q[:, 2]; nu, om1, om15 = M[j, g], M[j, np.minimum(g + 600, 863999)], M[j, np.minimum(g + 9000, 863999)]; foer = M[j, np.maximum(g - 20, 0)]; dyb = 1 - pris / np.minimum(nu, foer); hh = sp[j, g // 10]; tael = {}
    for h in HVEM:
        for d in DYB:
            m = maa[h] & tid & (dyb > d) & (dyb < .2); tael[h, d] = (len(set(zip(j[m], g[m] // 10))), usd[m].sum(), (usd[m] * dyb[m]).sum(), (usd[m] * (om1[m] / pris[m] - 1)).sum(), (usd[m] * (om15[m] / pris[m] - 1)).sum(), len(set(j[m])), np.median(dyb[m] / hh[m]) if m.any() else np.nan)
    # 2) som konto
    for sag, (andre, lat, hv, maker, glid) in SAG.items():
        D = []
        for k in range(3 if andre else 1): gg = np.random.default_rng(fr * 10 + k); D.append((X[gg.random(len(X)) >= andre], gg.random(len(q)) >= andre))
        for h, d, c, (un, (c2, T, y)) in product(HVEM, DYB, BRED, UD.items()):
            for K in (145., 725.):
                if K > 145 and not (c == 0 and un == "begge"): continue
                w = [dybe(*kol(a), a[:, 3].copy(), *kol(q[b]), maa[h][b], M, sp, kt, K, K / (56 if h == "top" else 80), d, c, lat + 10, c2, T, y, lat, maker, glid) for a, b in D]
                ud[h, d, c, un, K, sag] = (100 * (np.mean([z[0] for z in w]) / K - 1), np.mean([z[1] for z in w]), 100 * np.mean([z[2][3] for z in w]) / K)
    return dag, ud, tael, int(er_top.sum()), len(moent)


def main():
    alle = sorted(x[1:-4] for x in os.listdir(MAPPE) if x.startswith("m2")); set_ = set(alle[::2]); dage = sorted(d for d in alle if d in set_ and os.path.exists(f"{MAPPE}/v{d}.pkl")); t0 = time.time(); en(dage[0])
    with ProcessPoolExecutor(4) as ex: R = {d: r for d, *r in ex.map(en, dage)}
    print("DB", len(dage), "dage, valget må se | sek.", round(time.time() - t0), flush=True)
    for h in HVEM:
        for d in DYB: a = np.array([R[x][1][h, d] for x in dage]); print("DB solgt mere end %.2f%% under Binance (%s): pr. dag %.0f gange i %.0f par for %.0f USD, værdi mod kursen nu %.1f, efter 1 min %.1f, efter 15 min %.1f USD | dage med plus efter 15 min %d af %d | dybde i halve spreads %.1f" % (100 * d, h, *a[:, 0:1].mean(0), a[:, 5].mean(), *a[:, 1:5].mean(0), (a[:, 4] > 0).sum(), len(a), np.nanmedian(a[:, 6])), flush=True)
    n = defaultdict(list); jan = [d for d in dage if periode(d) == "jan-jun"]
    for k in R[dage[0]][0]: a = np.array([R[d][0][k][0] for d in dage]); n[k[-1], k[4]].append((np.mean([R[d][0][k][0] for d in jan]), a.mean(), (a > 0).sum(), a.min(), np.mean([R[d][0][k][1] for d in dage]), np.mean([R[d][0][k][2] for d in dage]), k, [np.mean([R[d][0][k][0] for d in dage if periode(d) == p] or [np.nan]) for p in ("jan-jun", "jul-sep", "okt-dec")]))
    for (sag, K), v in n.items():
        print("DB %s %.0f USD: %d udgaver, %d i plus, median %+.3f %%/dag" % (sag, K, len(v), sum(x[1] > 0 for x in v), np.median([x[1] for x in v])), flush=True)
        for x in sorted(v, key=lambda x: -x[0])[:12]: print("DB %-10s %3.0f | jan-jun %+.2f | alle 24 %+.2f (%d i plus, værste %+.2f), %.0f køb, værdi efter 1 min %+.2f | %s | perioder %s" % (sag, K, x[0], x[1], x[2], x[3], x[4], x[5], x[6][:4], " ".join("%+.2f" % p for p in x[7])), flush=True)


if __name__ == "__main__":
    main()
