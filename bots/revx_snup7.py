"""Runde 15, del 9: glemte salgsbud, valgt efter den HÅRDE regning (langsom bot, konkurrenter, højere gebyr) på januar-juni alene. Den bedste prøves derefter én gang på juli-december og på de 12 nye dage.
Spørgsmålet er, om en strengere købsgrænse eller et hurtigere salg gør reglen mere robust. Den låste regel (0,3 %, 0,8, 2 timer) er med som målestok."""
import itertools
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from . import revolutx as rx
from .revx_snup3 import konto

MAPPE = "revxdata"
GITTER = list(itertools.product((.003, .004, .005, .007), (0., .4, .8), (600, 1800, 7200)))         # købsgrænse, salg over midten som andel af det halve spread, sekunder til markedspris


def en(dag):
    H, B = pickle.load(open(f"{MAPPE}/{dag}.pkl", "rb")), pickle.load(open(f"{MAPPE}/m{dag}.pkl", "rb"))
    navne, X, M, bs, sp, ur = rx.klargoer(H, B); kt = np.zeros(len(navne)); fr = int(dag.replace("-", ""))
    if os.path.exists(f"{MAPPE}/kurstrin.pkl"):
        q = pickle.load(open(f"{MAPPE}/kurstrin.pkl", "rb")); kt = np.array([q.get(s, 0.) for s in navne])
    r = np.concatenate([np.c_[H[s][H[s][:, 3] > 0][:, :3], np.full((H[s][:, 3] > 0).sum(), j)] for j, s in enumerate(navne)]); r = r[np.argsort(r[:, 0], kind="stable")]
    k = (r[:, 0].copy(), r[:, 3].astype(np.int64), r[:, 1].copy(), r[:, 2].copy()); ud = np.zeros((len(GITTER), 2, 2))
    for s, (andre, lat, hv, maker, glid) in enumerate((rx.NORMAL, rx.HAARDT)):
        for q in range(4 if andre else 1):
            Y = X[np.random.default_rng(fr * 10 + q).random(len(X)) >= andre]; y = (Y[:, 0].copy(), Y[:, 4].astype(np.int64), Y[:, 1].copy(), Y[:, 2].copy(), Y[:, 3].copy())
            for i, (x, c2, T) in enumerate(GITTER):
                for l, K in enumerate((145., 725.)):
                    ud[i, s, l] += (konto(*k, *y, M, bs, sp, kt, K, x, 0., hv, c2, T, .25, lat, maker, glid)[0][0] / K - 1) / (4 if andre else 1)
    return dag, ud


def main():
    dage = sorted(x[1:-4] for x in os.listdir(MAPPE) if x.startswith("m2")); t0 = time.time(); en(dage[0])
    with ProcessPoolExecutor(4) as ex:
        R = list(ex.map(en, dage))
    A = 100 * np.array([r[1] for r in R]); d = np.array([r[0] for r in R]); P = {"jan-jun": d < "2026-07", "jul-sep": (d >= "2026-07") & (d < "2026-10"), "okt-dec": (d >= "2026-10") & ~np.isin(d, NYE), "8.-21. dec": np.isin(d, NYE)}
    print("S8", len(d), "dage", {k: int(v.sum()) for k, v in P.items()}, "| sek.", round(time.time() - t0), flush=True)
    v = A[P["jan-jun"]].mean(0)[:, 1].mean(1); o = np.argsort(-v); grund = GITTER.index((.003, .8, 7200))
    for i in [*o[:6], grund, o[-1]]:
        print("S8 %s køb under %.1f%%, salg %.1f x spread, marked efter %d min | hårdt 1.000/5.000 kr: %s | som regnet: %s" % ("LÅST" if i == grund else "nr. %d" % (list(o).index(i) + 1), 100 * GITTER[i][0], GITTER[i][1], GITTER[i][2] / 60,
              ", ".join("%s %+.2f/%+.2f" % (k, *A[z, i, 1].mean(0)) for k, z in P.items()), ", ".join("%s %+.2f/%+.2f" % (k, *A[z, i, 0].mean(0)) for k, z in P.items())), flush=True)
    b = o[0]; print("S8 bedste valgt på jan-jun, hårdt, dag for dag (1.000 kr) efter juni:", " ".join("%+.1f" % x for x in A[~P["jan-jun"], b, 1, 0]), "| plus %d af %d" % ((A[~P["jan-jun"], b, 1, 0] > 0).sum(), (~P["jan-jun"]).sum()))
    for j, navn in enumerate(("købsgrænse", "salg", "tid")):
        print("S8 snit af alle efter", navn, {g: " ".join("%s %+.2f" % (k, A[z][:, [i for i, q in enumerate(GITTER) if q[j] == g], 1].mean()) for k, z in P.items()) for g in sorted({q[j] for q in GITTER})})


NYE = ["2026-12-%02d" % x for x in (8, 9, 10, 11, 12, 14, 15, 16, 17, 18, 20, 21)]
if __name__ == "__main__":
    main()
