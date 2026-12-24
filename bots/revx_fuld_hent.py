"""Rettelse: på 36 af dagene blev der højst hentet 1.500 handler pr. par (4.000 for de vilde), så de travleste mønter manglede morgenen på deres travleste dage. Her hentes de par forfra i fuld længde.
Gemmes kun i Actions' interne cache som fuld.pkl og lægges ind over de gamle med revx_ret.py. Ingen kurser i udskriften."""
import os
import pickle
import time

import numpy as np
from . import revolutx as rx

MAPPE = "revxdata"


def afkortet(h): return len(h) >= 1500 and len(h) % 100 == 0 and h[0, 0] > 60


if __name__ == "__main__":
    t0 = time.time(); L = []; ud = {}
    for x in sorted(os.listdir(MAPPE)):
        if x.endswith(".pkl") and (x.startswith("2026-") or x[1:6] == "2026-" and x[0] in "vf"):
            D = pickle.load(open(f"{MAPPE}/{x}", "rb")); H = D if x[0] == "2" else D[0]; L += [(x, x[-14:-4], p, len(h), h[0, 0] / 3600) for p, h in H.items() if afkortet(h)]
    print("RF", len(L), "par-dage skal hentes forfra", flush=True)
    for x, dag, p, n, t in L:
        try: h = rx.handler(p, dag, 600)
        except Exception as e: print("RF fejl", dag, p, repr(e)[:150], flush=True); continue
        ud[x, p] = h; print("RF %s %-10s før %d handler fra kl. %.1f, nu %d fra kl. %.1f | sek. %d" % (x[:-4], p, n, t, len(h), h[0, 0] / 3600, time.time() - t0), flush=True); pickle.dump(ud, open(f"{MAPPE}/fuld.pkl", "wb"))
