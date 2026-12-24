"""Runde 13, del 17: slutprøve med samme regnestykke som papirforsøget (bots/fastebud.py): botten opdager først egne handler efter forsinkelsen, så ét kurshop kun rammer et gammelt bud én gang.
FASE=valg: gitter på otte dage fra september-december, til valg af en udgave til markedet nu. Ellers: de låste regler på alle dage, der ligger i cachen."""
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from . import fastebud as fb
from .revx6 import tael
from .revx9 import trin_af

MAPPE = "revxdata"
VALGT = (.001, .9, .0025, 1., .7)                                   # låst 22. dec. kl. 15:47 UTC ud fra januar-juni
NY = (.002, .95, .0015, .75, .7)                                    # låst 22. dec. kl. 16:42 UTC ud fra otte dage i september-december (revxH), før de seks usete dage var åbnet
USET = ["2026-10-14", "2026-10-29", "2026-11-09", "2026-11-22", "2026-12-07", "2026-12-19"]      # åbnes én gang for begge regler
MAADER = {"som regnet": (0., 0), "andre tager halvdelen": (.5, 0), "hård": (0., 1), "halvdelen og hård": (.5, 1)}


def en(x):
    dag, trin, regler, laes = x
    H, B = pickle.load(open(f"{MAPPE}/{dag}.pkl", "rb")), pickle.load(open(f"{MAPPE}/m{dag}.pkl", "rb"))
    navne, X, M, bs, sp, ur = fb.klargoer(H, B); kt = np.array([trin.get(s, 0.) for s in navne]); ud = []
    for K in (145., 725.):
        for andre, haard in MAADER.values():
            r = []
            for k in range(laes if andre else 1):
                Y = X[np.random.default_rng(int(dag.replace("-", "")) * 10 + k).random(len(X)) >= andre]
                a = (Y[:, 0].copy(), Y[:, 4].astype(np.int64), Y[:, 1].copy(), Y[:, 2].copy(), Y[:, 3].copy(), M, bs, sp, ur, kt, K, haard)
                r.append([fb.handl(*a, regel) for regel in regler])
            ud.append(np.array(r, float).mean(0) / [K, 1, K, 1] - [1, 0, 0, 0])
    return np.array(ud).reshape(2, len(MAADER), len(regler), 4)                 # konto x måde x regel x (afkast, handler, omsat, udnyttet)


def main():
    dage = [d for d in sorted(x[1:-4] for x in os.listdir(MAPPE) if x.startswith("m2")) if os.environ.get("FRA", "") <= d <= os.environ.get("TIL", "9")]
    valg, t0, trin = os.environ.get("FASE") == "valg", time.time(), trin_af()
    regler = [(h, .95, .0015, k, .7) for h in (.001, .0015, .002, .003) for k in (.3, .5, .75, 1., 1.5)] if valg else [VALGT] + ([NY] if NY else [])
    with ProcessPoolExecutor(4) as ex:
        A = np.array(list(ex.map(en, [(d, trin, regler, 1 if valg else 5) for d in dage])))
    print("SL", len(dage), "dage", dage, len(regler), "regler | sek.", round(time.time() - t0), flush=True)
    if valg:
        for i, K in enumerate(("1.000 kr", "5.000 kr")):
            for j, navn in enumerate(MAADER):
                print("SL ==", K, navn)
                for h in sorted({r[0] for r in regler}):
                    print("SL    spread fra %.2f%% | " % (100 * h) + "  ".join("uro %.2f: %+.2f%% (%d)" % (regler[q][3], 100 * A[:, i, j, q, 0].mean(), (A[:, i, j, q, 0] > 0).sum()) for q in range(len(regler)) if regler[q][0] == h), flush=True)
        return
    for q, regel in enumerate(regler):
        print("SL regel", regel)
        for i, K in enumerate(("1.000 kr", "5.000 kr")):
            for j, navn in enumerate(MAADER):
                for pn, fra, til in (("jan-jun", "2026-01", "2026-07"), ("jul-sep", "2026-07", "2026-10"), ("okt-dec", "2026-10", "2027"), ("USETE", "", ""), ("alle", "", "9")):
                    ix = [k for k, d in enumerate(dage) if (d in USET if pn == "USETE" else fra <= d < til)]
                    if ix:
                        x = A[ix, i, j, q]
                        print("SL %s %-22s %-8s %s | handler %.0f omsat %.1fx udnyttet %.1f%s" % (K, navn, pn, tael(x[:, 0]), *x[:, 1:].mean(0), " | " + " ".join("%+.2f" % (100 * y) for y in x[:, 0]) if len(ix) < 20 else ""), flush=True)


if __name__ == "__main__":
    main()
