"""Runde 17: faste bud, der er solgt på forhånd. Læg et gratis købsbud i den ene valuta (fx NEAR/EUR), og sælg mønten straks i den anden (NEAR/USD, 0,09 %), når nogen sælger til os. Så ejer vi kun mønten i et halvt sekund.
Buddet regnes baglæns fra den anden valutas købsbud: minus gebyr, minus omkostningen ved at veksle tilbage, minus den gevinst, vi vil have. Første spørgsmål: hvor mange penge er der i det?"""
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor

import numba as nb
import numpy as np
from . import revolutx as rx

MAPPE, FRA, TIL = "revxdata", os.environ.get("FRA", ""), os.environ.get("TIL", "9")
VEKSEL = float(os.environ.get("VEKSEL", ".0005"))
MARGIN = (.0005, .001, .0015, .002, .003, .005)


@nb.njit(cache=True)
def par(t, p, q, MA, bsA, forhold, hB, hA, m, veksel, loft, lat, tol=.0003, start=108000, slut=rx.TRIN - 610):
    """t, p, q: salg i A i tidsorden. forhold: (1 + skæv B) / (1 + skæv A) pr. sekund. Giver (handler, omsat, gevinst, gange forældet, tab på forældede, sekunder med bud)."""
    i, N, bud, vent = 0, len(t), 0., 0; n = 0; oms = gev = tab = sek = 0.; gl = 0
    while i < N and t[i] * 10 < start: i += 1
    for g in range(start, slut):
        k = g - lat; s = k // 10; salg = forhold[s] * (1 - hB[s]) * (1 - .0009 - veksel)          # det, en mønt til M_A giver i den anden valuta efter gebyr
        ok = hB[s] > 0 and hA[s] > 0 and g >= vent
        b = MA[k] * min(salg / (1 + m), 1 - .0002) if ok else 0.                                  # aldrig over parrets egen midte
        if bud <= 0 or b <= 0 or bud > b * (1 + tol) or bud < b * (1 - 2 * tol): bud = b
        if bud > 0:
            sek += .1
            if bud > MA[g] * (1 + bsA / 2 + .0011):                                              # forældet: andre sælger til os med det samme
                y = loft * (MA[min(g + lat, slut)] * salg / bud - 1); gev += y; tab += y; gl += 1; oms += loft; bud = 0.; vent = g + lat
        while i < N and t[i] * 10 < g + 1:
            if bud > 0 and p[i] < bud * (1 - 2e-5):
                v = min(loft, q[i] * bud); gev += v * (MA[min(g + lat, slut)] * salg / bud - 1); oms += v; n += 1; bud = 0.; vent = g + lat
            i += 1
    return n, oms, gev, gl, tab, sek


def en(dag):
    H, B = pickle.load(open(f"{MAPPE}/{dag}.pkl", "rb")), pickle.load(open(f"{MAPPE}/m{dag}.pkl", "rb"))
    H = {s: x for s, x in H.items() if s.split("/")[0] in B and len(x) >= 20}; om = {v: rx.omregning(H, B, v) for v in ("USD", "EUR")}; D = {}
    for s, x in H.items():
        c, v = s.split("/"); F = rx.fair(B, s) * om[v]; sk, h = rx.skaevt_og_spread(x, F); m = B[c][0].astype(float) / (B["EUR"][0] if v == "EUR" else 1.)
        D[s] = (sk, h, (m * np.repeat(om[v] * (1 + sk), 10)), rx.samlet(x), B[c][1])
    ud = {}
    for s in D:
        c, v = s.split("/"); z = c + ("/EUR" if v == "USD" else "/USD")
        if z not in D: continue
        sk, h, M, x, b = D[s]; x = x[x[:, 3] < 0]
        for m in MARGIN:
            for loft in (18., 72.):
                ud[(s, m, loft)] = par(x[:, 0].copy(), x[:, 1].copy(), x[:, 2].copy(), M, b, (1 + D[z][0]) / (1 + sk), D[z][1], h, m, VEKSEL, loft, 3)
    return dag, ud


def main():
    dage = [d for d in sorted(x[1:-4] for x in os.listdir(MAPPE) if x.startswith("m2")) if FRA <= d <= TIL]; t0 = time.time()
    with ProcessPoolExecutor(4) as ex:
        R = list(ex.map(en, dage))
    print("SK", len(dage), "dage", dage[0], dage[-1], "| veksling %.2f%% | sek." % (100 * VEKSEL), round(time.time() - t0), flush=True)
    for m in MARGIN:
        for loft in (18., 72.):
            A = np.array([np.sum([u[k] for k in u if k[1:] == (m, loft)], 0) for _, u in R])
            print("SK margin %.2f%%, højst %2.0f USD pr. handel: %.0f handler/dag, omsat %.0f USD/dag, gevinst %+.2f USD/dag (heraf tab på forældede bud %+.2f, %.0f gange), plus %d af %d dage | pr. dag: %s" % (
                100 * m, loft, A[:, 0].mean(), A[:, 1].mean(), A[:, 2].mean(), A[:, 4].mean(), A[:, 3].mean(), (A[:, 2] > 0).sum(), len(A), " ".join("%+.1f" % x for x in A[:, 2])), flush=True)
    s = {}
    for _, u in R:
        for (p, m, loft), v in u.items():
            if (m, loft) == (.001, 18.): e = s.setdefault(p, [0, 0, 0., 0.]); e[0] += 1; e[1] += v[0]; e[2] += v[2]; e[3] += v[4]
    print("SK par:", ", ".join("%s %d dage %d handler %+.2f USD (forældede %+.2f)" % (p, *v) for p, v in sorted(s.items(), key=lambda x: -x[1][2])[:16]), "| værst:", ", ".join("%s %+.2f" % (p, v[2]) for p, v in sorted(s.items(), key=lambda x: x[1][2])[:8]))


if __name__ == "__main__":
    main()
