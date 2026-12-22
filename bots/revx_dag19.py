"""Kontrol: samme regnestykke som papirforsøget, men på søgningens gemte kurser, dag for dag. Er 19. december virkelig en dårlig dag, og hvilke mønter gjorde det? Kun samlede tal."""
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from . import revolutx_ny as ny

MAPPE = "revxdata"


def en(dag):
    G, C = (pickle.load(open(f"{MAPPE}/{x}{dag}.pkl", "rb")) for x in ("", "m")); G2, W, C2, trin = pickle.load(open(f"{MAPPE}/v{dag}.pkl", "rb"))
    r = {x["konto"]: x for x in ny.regn(dag, G, C, trin, dict(ny.SALDO), (G2, C2, W))}; ud = {}
    if os.environ.get("MOENT") == dag:
        for m in sorted({p.split("/")[0] for p in {**G, **G2}}):
            u = lambda D: {p: v for p, v in D.items() if p.split("/")[0] != m}; q = {x["konto"]: x for x in ny.regn(dag, u(G), C, trin, dict(ny.SALDO), (u(G2), C2, W))}; ud[m] = {k: 100 * (r[k]["afkast"] - q[k]["afkast"]) for k in ("glemte-1", "glemte-2", "begge-1", "begge-2")}
    return dag, {k: (100 * x["afkast"], x["handler"]) for k, x in r.items()}, ud


if __name__ == "__main__":
    dage = sorted(x[1:-4] for x in os.listdir(MAPPE) if x.startswith("v2") and os.path.exists(f"{MAPPE}/m{x[1:-4]}.pkl") and os.path.exists(f"{MAPPE}/{x[1:-4]}.pkl")); print("D9", len(dage), "dage", "| filer for 12-19:", sorted(x for x in os.listdir(MAPPE) if "12-19" in x), flush=True)
    with ProcessPoolExecutor(4) as ex: L = [*ex.map(en, dage)]
    for d, r, ud in L:
        print("D9", d, " ".join("%s %+.1f" % (k, r[k][0]) for k in ("glemte-1", "glemte-2", "hurtig-1", "hurtig-2", "vild-1", "vild-2", "begge-1", "begge-2", "begge-3", "begge-4")), flush=True)
        for k in ("glemte-1", "begge-1", "begge-2") if ud else (): print("D9 %s uden mønten ville %s ændre sig (bidrag i %%):" % (d, k), " ".join("%s %+.2f" % (m, v[k]) for m, v in sorted(ud.items(), key=lambda z: z[1][k]) if abs(v[k]) > .05)[:900], flush=True)
