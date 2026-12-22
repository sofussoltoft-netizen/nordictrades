"""Runde 20, del 3: mønter på udsalg. Nogle gange handles en mønt i timevis langt under Binances kurs på Revolut X (INIT op til 20 % den 19. december), måske fordi den ikke kan flyttes mellem børserne. Bliver forskellen indhentet samme dag?
Køb, når andre har købt mindst X under Binance i mindst fem minutter, og sælg, når forskellen er væk igen, eller når dagen er slut. Vi betaler 0,1 % mere end den seneste køber og får 0,1 % mindre end den seneste sælger, plus 0,09 % i gebyr hver vej.
Gevinsten deles i to: det, forskellen gav, og det, mønten selv gjorde på Binance imens."""
import os
import pickle
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from . import revolutx as rx
from .revx_uden import NYE, periode

MAPPE = "revxdata"
X, UD = (.01, .015, .02, .03, .05, .08), (.002, .005, .01)                                           # rabat, der skal til; rabat tilbage, når vi sælger
SLIP, GEBYR = .001, .0009


def handler(x, F, g, ud):
    """Én mønt, én dag. Køb ved g i rabat, salg ved ud. Giver [(købt, solgt, afkast, heraf rabat, heraf Binance)]."""
    r = x[:, 1] / F[np.minimum(x[:, 0].astype(int), rx.S - 1)] - 1; K, V = x[:, 3] > 0, x[:, 3] < 0; tk, rk, pk = x[K, 0], r[K], x[K, 1]; tv, rv, pv = x[V, 0], r[V], x[V, 1]; L, fri = [], 0.
    for i in range(3, len(tk)):
        if tk[i] < max(fri, 1800) or tk[i] > rx.S - 7200 or rk[i] > -g: continue
        a = np.searchsorted(tk, tk[i] - 600)                                                          # de seneste ti minutters køb: mindst tre, alle med rabat, og spredt over mindst fem minutter
        if i - a < 3 or tk[i] - tk[a] < 300 or (rk[a:i] > -g).any(): continue
        kob = pk[i] * (1 + SLIP); s = np.searchsorted(tv, tk[i] + 1); z = np.flatnonzero(rv[s:] >= -ud); slut = np.searchsorted(tv, rx.S - 600) - 1
        j = min(s + z[0], slut) if len(z) else slut
        if j < s: continue
        salg = pv[j] * (1 - SLIP); b = F[int(tv[j])] / F[int(tk[i])] - 1; af = salg / kob * (1 - 2 * GEBYR) - 1; L.append((tk[i], tv[j], af, (1 + af) / (1 + b) - 1, b, rk[i])); fri = tv[j]
    return L


def en(dag):
    H, B = pickle.load(open(f"{MAPPE}/{dag}.pkl", "rb")), pickle.load(open(f"{MAPPE}/m{dag}.pkl", "rb"))
    H = {s: x for s, x in H.items() if s.split("/")[0] in B and len(x) >= 20}; om = {v: rx.omregning(H, B, v) for v in ("USD", "EUR")}; ud, skaev = {}, []
    for s, x in H.items():
        F = rx.fair(B, s) * om[s.split("/")[1]]; r = x[:, 1] / F[np.minimum(x[:, 0].astype(int), rx.S - 1)] - 1; h = (x[:, 0] // 3600).astype(int); skaev += [(s, k, np.median(r[h == k])) for k in range(24) if (h == k).sum() >= 10]
        for g in X:
            for u in UD:
                if u < g: ud.setdefault((g, u), []).extend((s, *l) for l in handler(x, F, g, u))
    return dag, ud, skaev


def main():
    dage = sorted(x[1:-4] for x in os.listdir(MAPPE) if x.startswith("m2")); t0 = time.time()
    with ProcessPoolExecutor(4) as ex:
        R = {r[0]: r[1:] for r in ex.map(en, dage)}
    P = ("jan-jun", "jul-sep", "okt-dec", "8.-21. dec"); print("S11", len(dage), "dage | sek.", round(time.time() - t0), flush=True)
    a = np.array([v for d in dage for _, _, v in R[d][1]]); print("S11 partimer", len(a), "| andel med rabat over 1/2/3/5/10 %:", " ".join("%.2f%%" % (100 * (a < -g).mean()) for g in (.01, .02, .03, .05, .1)), "| dyrere end Binance over 1/2/3/5/10 %:", " ".join("%.2f%%" % (100 * (a > g).mean()) for g in (.01, .02, .03, .05, .1)), flush=True)
    m = defaultdict(int)
    for d in dage:
        for s, k, v in R[d][1]:
            if v < -.02: m[d + " " + s] += 1
    print("S11 par med over 2 % rabat, timer:", sorted(m.items(), key=lambda q: -q[1])[:30], flush=True)
    for g in X:
        for u in UD:
            if u >= g: continue
            ud = []
            for p in P:
                D = [d for d in dage if periode(d) == p]; L = [l for d in D for l in R[d][0].get((g, u), ())]; dg = [sum(l[3] for l in R[d][0].get((g, u), ())) * .25 for d in D]
                ud.append("%s %d handler, snit %+.2f%% (rabat %+.2f, Binance %+.2f), plus %d, pr. dag %+.2f%%" % (p, len(L), *(100 * np.mean([l[i] for l in L]) if L else 0 for i in (3, 4, 5)), sum(l[3] > 0 for l in L), 100 * np.mean(dg)))
            print("S11 rabat over %.1f%%, ud ved %.1f%% |" % (100 * g, 100 * u), " | ".join(ud), flush=True)
    for d in dage:
        for l in R[d][0].get((.03, .005), ()): print("S11 handel", d, l[0], "købt kl. %s, solgt %s, %+.2f%% (rabat %+.2f, Binance %+.2f), rabat ved køb %.1f%%" % (*(time.strftime("%H:%M", time.gmtime(v)) for v in l[1:3]), *(100 * v for v in l[3:6]), 100 * l[6]), flush=True)


if __name__ == "__main__":
    main()
