"""Runde 30, del 3: hvor meget må gå galt, før glemte bud begge veje ikke længere giver 5 % om måneden (0,16 % pr. dag)? Reglen er låst.
1) Vi når kun en del af de glemte salgsbud, fordi andre er hurtigere. Et salgsbud og alle handler på samme par i samme fem sekunder er én mulighed. 2) En typisk måned, trukket tilfældigt blandt dagene.
3) Skat: gevinster beskattes som personlig indkomst (37-52 %), tab giver kun ca. 26 % tilbage. Hvad er der tilbage?"""
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numba as nb
import numpy as np
from . import revolutx as rx
from .revx_streng import SAG
from .revx_uden import periode
from .revx_udgang import klar, kol, konto3

MAPPE = "revxdata"; REGEL = (.004, .8, 14400, -.001); ANDELE = (1., .5, .25, .1)


@nb.njit(cache=True)
def konto4(t1, w1, p1, q1, t2, w2, p2, q2, s2, t3, w3, p3, q3, M, H, kt, K, x, hv, c2, T, y, andel, lat, maker, glid, taker=.0009, start=108000, slut=rx.TRIN - 610):
    """konto3, der også husker hver handels gevinst (lukket position): giver (saldo, antal, sum af gevinster, sum af tab, vundne)."""
    P = M.shape[0]; ejer, siden, salg, kost, ind, liste = np.zeros(P), np.zeros(P), np.zeros(P), np.zeros(P), np.zeros(P), np.zeros(P, np.int64)
    penge, n, L, i, k, l, gev, tab, vundet = K, 0, 0, 0, 0, 0, 0., 0., 0
    while i < len(t1) and t1[i] * 10 < start: i += 1
    while k < len(t2) and t2[k] * 10 < start: k += 1
    while l < len(t3) and t3[l] * 10 < start: l += 1
    for g in range(start, slut + 1):
        for z in range(L - 1, -1, -1):
            j = liste[z]; m = M[j, g - lat]; h = H[j, (g - lat) // 10]
            if ejer[j] > 0:
                if g - siden[j] > T * 10 or g == slut:
                    v = ejer[j] * M[j, g] * (1 - max(H[j, g // 10], .0005) - taker); penge += v; ind[j] += v; ejer[j] = salg[j] = 0.
                else:
                    a = m * (1 + (max(c2 * h, .0002) if g - siden[j] < T * 5 else 0.))
                    if g - siden[j] >= lat and (salg[j] <= 0 or salg[j] < a * .9997 or salg[j] > a * 1.0006): salg[j] = np.ceil(a / kt[j] - 1e-9) * kt[j] if kt[j] > 0 else a
            if ejer[j] <= 0:
                r = ind[j] - kost[j]; n += 1
                if r > 0: gev += r; vundet += 1
                else: tab -= r
                kost[j] = ind[j] = 0.; L -= 1; liste[z] = liste[L]
        while i < len(t1) and t1[i] * 10 < g + 1:
            j = w1[i]; kr = p1[i] * (1 + x)
            if g // 10 < rx.S - 3600 and M[j, g - lat - 1] > kr and M[j, g - lat - hv] > kr and H[j, (g - lat) // 10] > 0:
                v = min(penge / (1 + taker), andel * K - ejer[j] * p1[i], q1[i] * p1[i])
                if v > 1:
                    if ejer[j] <= 0:
                        siden[j] = g
                        if kost[j] == 0: liste[L] = j; L += 1
                    ejer[j] += v / (p1[i] * (1 + glid)); penge -= v * (1 + taker); kost[j] += v * (1 + taker)
            i += 1
        while k < len(t2) and t2[k] * 10 < g + 1:
            j = w2[k]
            if s2[k] > 0 and ejer[j] > 0 and salg[j] > 0 and p2[k] > salg[j] * (1 + 2e-5):
                v = min(ejer[j], q2[k]); ejer[j] -= v; penge += v * salg[j] * (1 - maker); ind[j] += v * salg[j] * (1 - maker)
                if ejer[j] * salg[j] < .05: penge += ejer[j] * salg[j] * .99; ind[j] += ejer[j] * salg[j] * .99; ejer[j] = salg[j] = 0.
            k += 1
        while l < len(t3) and t3[l] * 10 < g + 1:
            j = w3[l]
            if y < 1 and ejer[j] > 0 and g - siden[j] >= lat and p3[l] > M[j, g - lat - 1] * (1 + y) and p3[l] > M[j, g - lat - hv] * (1 + y):
                v = min(ejer[j], q3[l]); ejer[j] -= v; e = v * p3[l] * (1 - glid) * (1 - taker); penge += e; ind[j] += e
                if ejer[j] * p3[l] < .05: penge += ejer[j] * p3[l] * .99; ind[j] += ejer[j] * p3[l] * .99; ejer[j] = salg[j] = 0.
            l += 1
    for z in range(L):
        r = ind[liste[z]] - kost[liste[z]]; n += 1
        if r > 0: gev += r; vundet += 1
        else: tab -= r
    return penge, n, gev, tab, vundet


def en(dag):
    r, q, X, M, bs, sp, kt, moent = klar(dag); fr = int(dag.replace("-", "")); ud = {}; x, c2, T, y = REGEL
    o = np.lexsort((r[:, 0], r[:, 3])); a = r[o]; ny = np.r_[True, (np.diff(a[:, 3]) != 0) | (np.diff(a[:, 0]) > 5)]; gr = np.empty(len(r), np.int64); gr[o] = np.cumsum(ny) - 1; tjek = 0.
    for sag, (andre, lat, hv, maker, glid) in SAG.items():
        for share in ANDELE:
            antal = 4 if andre or share < 1 else 1
            for K in (145., 725.):
                w = []
                for k in range(antal):
                    g = np.random.default_rng(fr * 10 + k); Y = X[g.random(len(X)) >= andre]; Q = q[g.random(len(q)) >= andre]; R = r[g.random(gr.max() + 1)[gr] < share]
                    w.append(konto4(*kol(R), *kol(Y), Y[:, 3].copy(), *kol(Q), M, sp, kt, K, x, hv, c2, T, y, .25, lat, maker, glid))
                    if share == 1 and k == 0: tjek = max(tjek, abs(w[0][0] - konto3(*kol(R), *kol(Y), Y[:, 3].copy(), *kol(Q), M, sp, kt, K, x, hv, c2, T, y, .25, lat, maker, glid)[0]), abs(w[0][0] - K - w[0][2] + w[0][3]))
                m = np.mean(w, 0); ud[sag, share, K] = (100 * (m[0] / K - 1), m[1], 100 * m[2] / K, 100 * m[3] / K, m[4])
    return dag, ud, tjek


def main():
    dage = sorted(x[1:-4] for x in os.listdir(MAPPE) if x.startswith("v2") and os.path.exists(f"{MAPPE}/m{x[1:-4]}.pkl")); alle = sorted(x[1:-4] for x in os.listdir(MAPPE) if x.startswith("m2")); set_ = set() if os.environ.get("SET") == "ingen" else set(alle[::2]); t0 = time.time(); en(dage[0])
    with ProcessPoolExecutor(4) as ex: L = [*ex.map(en, dage)]
    R = {d: u for d, u, _ in L}; print("V5", len(dage), "dage | sek.", round(time.time() - t0), "| største afvigelse fra konto3 og fra gevinst minus tab", max(t for *_, t in L), flush=True); laast = [d for d in dage if d not in set_]; P = ("jan-jun", "jul-sep", "okt-dec", "8.-21. dec"); rng = np.random.default_rng(1)
    for K in (145., 725.):
        for sag in SAG:
            for share in ANDELE:
                a = np.array([R[d][sag, share, K] for d in dage]); b = np.array([R[d][sag, share, K][0] for d in laast]); G, T_ = a[:, 2].mean(), a[:, 3].mean()
                md = 100 * (np.prod(1 + rng.choice(b, (20000, 30)) / 100, 1) - 1); fast = rng.choice(b, (20000, 30)).sum(1)
                print("V5 %3.0f USD %-10s vi når %3.0f%% | alle %+.2f%%/dag, låste %+.2f (%d af %d i plus, værste %+.1f) | %s | %.0f handler/dag, %.0f%% vundet | gevinster %+.2f, tab -%.2f, efter skat 37/52%%: %+.2f/%+.2f | måned med fast indsats: median %+.0f%%, dårligste tiendedel %+.0f%%, under 5%%: %.0f%%" % (
                    K, sag, 100 * share, a[:, 0].mean(), b.mean(), (b > 0).sum(), len(b), b.min(), " ".join("%+.2f" % np.mean([R[d][sag, share, K][0] for d in dage if periode(d) == p]) for p in P if any(periode(d) == p for d in dage)), a[:, 1].mean(), 100 * a[:, 4].sum() / a[:, 1].sum(), G, T_, *[G * (1 - s) - T_ * (1 - .256) for s in (.37, .52)], np.median(fast), np.percentile(fast, 10), 100 * (fast < 5).mean()), flush=True)


if __name__ == "__main__":
    main()
