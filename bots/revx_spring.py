"""Runde 39: Live 22. december købte botten COOKIE, lige efter at mønten var sprunget 50 %, og tabte 5-9 % på ét minut. Skal den holde sig fra mønter, der netop har flyttet sig meget?
Glemte bud begge veje (reglen er låst) med ét ekstra krav til øjeblikket før købet: hvor meget kursen har flyttet sig de seneste 10 s, 1, 5, 15 og 60 min (op, ned eller begge veje), udsvinget på 10 min og på 24 timer.
Vælges på januar-juni hårdt regnet blandt de 24 dage, valget må se; resten er tjek. ÅBN=1: de låste dage med de udgaver, der står i KUN."""
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor

import numba as nb
import numpy as np
from .revx_streng import SAG
from .revx_uden import periode
from .revx_udgang import klar, kol, konto3

MAPPE = "revxdata"; REGEL = (.004, .8, 14400, -.001); GROV = .005; K = float(os.environ.get("K", "145")); TID = (100, 600, 3000, 9000, 36000); NAVN = ("10s", "1min", "5min", "15min", "60min", "udsving10min", "udsving24t"); P = ("jan-jun", "jul-sep", "okt-dec", "8.-21. dec")
U = [("nu", "", 9.)] + [(n, r, v) for n in NAVN[:5] for r in ("op", "ned", "begge") for v in (.003, .006, .01, .02, .03, .05)] + [(NAVN[5], "begge", v) for v in (.01, .02, .03, .05, .08, .12)] + [(NAVN[6], "begge", v) for v in (.15, .2, .3, .4, .6, 1.)]
if os.environ.get("KUN"): U = [("nu", "", 9.)] + [(a, b, float(c)) for a, b, c in (x.split() for x in os.environ["KUN"].split(";"))]


@nb.njit(cache=True)
def maal(t, w, M):
    F = np.zeros((len(t), 6))
    for i in range(len(t)):
        j, g = w[i], int(t[i] * 10) - 1; m = lo = hi = M[j, g]
        for a in range(5): F[i, a] = m / M[j, max(g - TID[a], 0)] - 1
        for h in range(max(g - 6000, 0), g, 10):
            x = M[j, h]
            if x < lo: lo = x
            if x > hi: hi = x
        F[i, 5] = hi / lo - 1
    return F


def en(dag):
    r, q, X, M, bs, sp, kt, moent = klar(dag); V = pickle.load(open(f"{MAPPE}/v{dag}.pkl", "rb"))[1]; fr = int(dag.replace("-", "")); j = r[:, 3].astype(int); g = np.maximum((r[:, 0] * 10).astype(int) - 1, 0)
    m = (bs[j] <= GROV) & (M[j, g] > r[:, 1] * 1.003); r = r[m]; j = j[m]; W = np.array([V.get(x, np.zeros(1440, np.float32)) for x in moent]); F = np.c_[maal(r[:, 0].copy(), j.astype(np.int64), M), W[j, np.maximum(r[:, 0].astype(int) // 60 - 1, 0)]]; ud = {}
    D = {}
    for sag, (andre, *_) in SAG.items():
        D[sag] = []
        for k in range((4 if os.environ.get("KUN") else 2) if andre else 1): z = np.random.default_rng(fr * 10 + k); D[sag].append((X[z.random(len(X)) >= andre], q[z.random(len(q)) >= andre]))
    x, c2, T, y = REGEL
    for u in U:
        f = F[:, NAVN.index(u[0])] if u[0] != "nu" else F[:, 0]; ok = {"": np.ones(len(r), bool), "op": f <= u[2], "ned": f >= -u[2], "begge": np.abs(f) <= u[2]}[u[1]]; R = kol(r[ok])
        for sag, (andre, lat, hv, maker, glid) in SAG.items():
            w = [konto3(*R, *kol(a), a[:, 3].copy(), *kol(b), M, sp, kt, K, x, hv, c2, T, y, .25, lat, maker, glid) for a, b in D[sag]]; ud[u, sag] = (100 * (np.mean([z[0] for z in w]) / K - 1), np.mean([z[1] for z in w]))
    return dag, ud, (len(r), [np.percentile(np.abs(F[:, a]), (50, 90, 99)) for a in range(7)] if len(r) else None)


def main():
    dage = sorted(x[1:-4] for x in os.listdir(MAPPE) if x.startswith("v2") and os.path.exists(f"{MAPPE}/m{x[1:-4]}.pkl")); alle = sorted(x[1:-4] for x in os.listdir(MAPPE) if x.startswith("m2")); set_ = set() if os.environ.get("SET") == "ingen" else set(alle[::2]); dage = [d for d in dage if (d in set_) != bool(os.environ.get("AABN"))] if set_ else dage; t0 = time.time()
    with ProcessPoolExecutor(4) as ex: L = [*ex.map(en, dage)]
    R = {d: u for d, u, _ in L}; print("SP", len(dage), "dage,", len(U), "udgaver, konto", K, "| sek.", round(time.time() - t0), "| mulige køb pr. dag", round(np.mean([n for *_, (n, _) in L])), flush=True)
    for a in range(7): print("SP %-12s bevægelse før købet, 50/90/99 %%: %s" % (NAVN[a], " ".join("%.2f%%" % (100 * np.median([f[a][i] for *_, (_, f) in L if f])) for i in range(3))))
    s = lambda u, sag, p=None: float(np.mean([R[d][u, sag][0] for d in dage if p is None or periode(d) == p])); PP = [p for p in P if any(periode(d) == p for d in dage)]
    def vis(m, u):
        for sag in SAG: a = np.array([R[d][u, sag][0] for d in dage]); print("SP %-10s %-26s %-10s %+.2f%%/dag (%d af %d i plus, værste %+.1f), %.0f køb | %s" % (m, "%s %s %.1f%%" % (u[0], u[1], 100 * u[2]), sag, a.mean(), (a > 0).sum(), len(a), a.min(), np.mean([R[d][u, sag][1] for d in dage]), " ".join("%s %+.2f" % (p, s(u, sag, p)) for p in PP)), flush=True)
    vis("NU", U[0])
    if os.environ.get("KUN"): [vis("LÅST", u) for u in U[1:]]; return
    for u in sorted(U[1:], key=lambda u: -s(u, "hårdt", PP[0]))[:8]: vis("valgt", u)
    for u in sorted(U[1:], key=lambda u: -min(s(u, "hårdt", p) - s(U[0], "hårdt", p) for p in PP))[:5]: vis("alle per.", u)
    for u in U: print("SP alt %-26s hårdt %+.2f mellem %+.2f som regnet %+.2f | hårdt pr. periode %s" % ("%s %s %.1f%%" % (u[0], u[1], 100 * u[2]), *(s(u, x) for x in ("hårdt", "mellem", "som regnet")), " ".join("%+.2f" % s(u, "hårdt", p) for p in PP)))


if __name__ == "__main__":
    main()
