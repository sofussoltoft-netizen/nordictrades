"""Runde 20, del 3: er gevinsten ægte? I regnestykket sælges mønten også, når vores salgsbud bliver for billigt i forhold til Binance ("nogen snupper det"). Det er en antagelse.
Her slås den fra: der sælges kun, når nogen faktisk købte dyrere på Revolut X, ellers til markedspris efter to timer. Alt andet er uændret."""
import os
import pickle
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numba as nb
import numpy as np
from . import revolutx as fb
from . import revolutx as rx
from .revx_uden import REGLER, periode

MAPPE = "revxdata"
VALG = ("top 56", "top 56 + vilde over 15 %", "kun vilde over 15 %", "kun vilde over 30 %")


@nb.njit(cache=True)
def konto2(t1, w1, p1, q1, t2, w2, p2, q2, s2, M, bs, H, kt, K, x, xh, hv, c2, T, andel, lat, maker, glid, arb=1, taker=.0009, start=108000, slut=fb.TRIN - 610):
    """t1..: enkelte køb (hvert prisniveau for sig). t2..: samlede ordrer til vores faste salg. Giver (saldo, køb, omsat, solgt til markedet)."""
    P = M.shape[0]; ejer, siden, salg, liste = np.zeros(P), np.zeros(P), np.zeros(P), np.zeros(P, np.int64)
    penge, n, oms, tv, L, i, k = K, 0, 0., 0, 0, 0, 0; res, ant, V = np.zeros(P), np.zeros(P), np.zeros(3)
    while i < len(t1) and t1[i] * 10 < start: i += 1
    while k < len(t2) and t2[k] * 10 < start: k += 1
    for g in range(start, slut + 1):
        for z in range(L - 1, -1, -1):
            j = liste[z]; m = M[j, g - lat]; h = H[j, (g - lat) // 10]
            if g - siden[j] > T * 10 or g == slut:
                y = ejer[j] * M[j, g] * (1 - max(H[j, g // 10], .0005) - taker); V[2] += y; penge += y; res[j] += y; oms += y; ejer[j] = salg[j] = 0.; tv += 1
            else:
                a = m * (1 + (max(c2 * h, .0002) if g - siden[j] < T * 5 else 0.))
                if g - siden[j] >= lat and (salg[j] <= 0 or salg[j] < a * .9997 or salg[j] > a * 1.0006):
                    salg[j] = np.ceil(a / kt[j] - 1e-9) * kt[j] if kt[j] > 0 else a
                if arb and salg[j] > 0 and salg[j] < M[j, g] * (1 - bs[j] / 2 - .0011):
                    V[0] += ejer[j] * salg[j]
                    penge += ejer[j] * salg[j] * (1 - maker); res[j] += ejer[j] * salg[j] * (1 - maker); oms += ejer[j] * salg[j]; ejer[j] = salg[j] = 0.
            if ejer[j] <= 0:
                L -= 1; liste[z] = liste[L]
        while i < len(t1) and t1[i] * 10 < g + 1:
            j = w1[i]; kr = p1[i] * (1 + x + xh * H[j, (g - lat) // 10])
            if g // 10 < fb.S - 3600 and M[j, g - lat - 1] > kr and M[j, g - lat - hv] > kr and H[j, (g - lat) // 10] > 0:
                v = min(penge / (1 + taker), andel * K - ejer[j] * p1[i], q1[i] * p1[i])
                if v > 1:
                    if ejer[j] <= 0:
                        siden[j] = g; liste[L] = j; L += 1
                    ejer[j] += v / (p1[i] * (1 + glid)); penge -= v * (1 + taker); res[j] -= v * (1 + taker); ant[j] += 1; oms += v; n += 1
            i += 1
        while k < len(t2) and t2[k] * 10 < g + 1:
            j = w2[k]
            if s2[k] > 0 and ejer[j] > 0 and salg[j] > 0 and p2[k] > salg[j] * (1 + 2e-5):
                v = min(ejer[j], q2[k]); ejer[j] -= v; V[1] += v * salg[j]; penge += v * salg[j] * (1 - maker); res[j] += v * salg[j] * (1 - maker); oms += v * salg[j]
                if ejer[j] * salg[j] < .05:
                    penge += ejer[j] * salg[j] * .99; res[j] += ejer[j] * salg[j] * .99; ejer[j] = salg[j] = 0.
                    for z in range(L):
                        if liste[z] == j:
                            L -= 1; liste[z] = liste[L]; break
            k += 1
    return (penge, n, oms, tv), res, ant, V


def en(dag):
    H, B = pickle.load(open(f"{MAPPE}/{dag}.pkl", "rb")), pickle.load(open(f"{MAPPE}/m{dag}.pkl", "rb")); H2, V, B2, par = pickle.load(open(f"{MAPPE}/v{dag}.pkl", "rb")); top = set(H)
    navne, X, M, bs, sp, ur = rx.klargoer({**H2, **H}, {**B2, **B}); kt = np.array([par.get(s, 0.) for s in navne]); fr = int(dag.replace("-", "")); moent = np.array([s.split("/")[0] for s in navne]); er_top = np.array([s in top for s in navne])
    r = np.concatenate([np.c_[H.get(s, H2.get(s))[H.get(s, H2.get(s))[:, 3] > 0][:, :3], np.full((H.get(s, H2.get(s))[:, 3] > 0).sum(), j)] for j, s in enumerate(navne)]); r = r[np.argsort(r[:, 0], kind="stable")]; jr = r[:, 3].astype(np.int64)
    W = np.array([V.get(m, np.zeros(1440, np.float32)) for m in moent]); vild = W[jr, np.maximum(r[:, 0].astype(int) // 60 - 1, 0)]
    maa = {"top 56": er_top[jr], **{n: (vild >= float(n.split()[-2]) / 100) | (er_top[jr] if n[:3] == "top" else False) for n in VALG[1:]}}; ud = {}
    for navn, (x, c2) in REGLER.items():
        for sag, (andre, lat, hv, maker, glid) in (("som regnet", rx.NORMAL), ("hårdt", rx.HAARDT)):
            G = 3 if andre else 1; Y = [X[np.random.default_rng(fr * 10 + k).random(len(X)) >= andre] for k in range(G)]
            for arb in (1, 0):
                for n in VALG:
                    k = maa[n]; u = [konto2(r[k, 0].copy(), jr[k].copy(), r[k, 1].copy(), r[k, 2].copy(), y[:, 0].copy(), y[:, 4].astype(np.int64), y[:, 1].copy(), y[:, 2].copy(), y[:, 3].copy(), M, bs, sp, kt, 145., x, 0., hv, c2, 7200, .25, lat, maker, glid, arb) for y in Y]
                    b = np.mean([w[1] for w in u], 0) / 145; bm = defaultdict(float)
                    for j, v in enumerate(b): bm[moent[j]] += v
                    ud[navn, sag, arb, n] = (np.mean([w[0][0] for w in u]) / 145 - 1, np.mean([w[0][1] for w in u]), np.mean([w[3] for w in u], 0), max(bm.values()), bm.get("INIT", 0.), dict(bm))
    return dag, ud


def main():
    dage = sorted(x[1:-4] for x in os.listdir(MAPPE) if x.startswith("v2") and os.path.exists(f"{MAPPE}/m{x[1:-4]}.pkl")); t0 = time.time(); en(dage[0])
    with ProcessPoolExecutor(4) as ex: R = dict(ex.map(en, dage))
    P = [p for p in ("jan-jun", "jul-sep", "okt-dec", "8.-21. dec") if any(periode(d) == p for d in dage)]; print("S13", len(dage), "dage | sek.", round(time.time() - t0), flush=True)
    for navn in REGLER:
        for sag in ("som regnet", "hårdt"):
            for n in VALG:
                for arb in (1, 0):
                    ud = []
                    for p in P:
                        D = [d for d in dage if periode(d) == p]; a = np.array([R[d][navn, sag, arb, n][0] for d in D]) * 100; V = sum(R[d][navn, sag, arb, n][2] for d in D); V = 100 * V / max(V.sum(), 1e-9)
                        ud.append("%s %+.2f (%d af %d), %.0f køb, uden INIT %+.2f, uden dagens bedste %+.2f, solgt: snuppet %.0f%% køber %.0f%% marked %.0f%%" % (p, a.mean(), (a > 0).sum(), len(a), np.mean([R[d][navn, sag, arb, n][1] for d in D]), np.mean([a[i] - 100 * R[d][navn, sag, arb, n][4] for i, d in enumerate(D)]), np.mean([a[i] - 100 * R[d][navn, sag, arb, n][3] for i, d in enumerate(D)]), *V))
                    print("S13 %-6s %-10s %-25s %-14s" % (navn, sag, n, "som før" if arb else "kun købere"), " | ".join(ud), flush=True)


if __name__ == "__main__":
    main()
