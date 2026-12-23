"""Kontrol: henter papirforsøgets kode selv en hel dag rigtigt, også de vilde mønter? Sammenlignes med de kurser, søgningen allerede har for samme dag. Kun samlede tal skrives ud."""
import os
import pickle
import time

import numpy as np
from . import revolutx_ny as ny

MAPPE, DAG = "revxdata", os.environ.get("DAG", "2026-12-20")


def ens(a, b):
    return a.shape == b.shape and np.allclose(a, b, equal_nan=True)


if __name__ == "__main__":
    t0 = time.time(); P = ny.revolut("/configuration/pairs"); P = P.get("data", P); par = {p: float(v["quote_step"]) for p, v in P.items() if p.split("/")[0] not in ny.UDELADT and p.split("/")[-1] in ("USD", "EUR")}
    H, B = ny.hent(DAG, par); print("NH", DAG, len(par), "par i alt, hentet", len(H), "par og", len(B), "mønter | sek.", round(time.time() - t0), flush=True)
    H2, B2, V = ny.hent_vilde(DAG, par, H, B); print("NH vilde:", len(H2), "ekstra par:", " ".join(sorted(H2)), "|", len(B2), "ekstra mønter,", len(V), "mønter med udsving | sek.", round(time.time() - t0), flush=True)
    ny_ = {r["konto"]: r for r in ny.regn(DAG, H, B, par, dict(ny.SALDO), (H2, B2, V))}
    f = [f"{MAPPE}/{x}{DAG}.pkl" for x in ("", "m", "v")]
    if all(map(os.path.exists, f)):
        G, C = (pickle.load(open(x, "rb")) for x in f[:2]); G2, W, C2, trin = pickle.load(open(f[2], "rb"))
        print("NH samme 56 par:", set(H) == set(G), "| kun nu:", sorted(set(H) - set(G)), "| kun før:", sorted(set(G) - set(H)), "| ens handler:", sum(ens(H[p], G[p]) for p in H if p in G), "af", len(H))
        print("NH samme vilde par:", set(H2) == set(G2), "| kun nu:", sorted(set(H2) - set(G2)), "| kun før:", sorted(set(G2) - set(H2)), "| ens handler:", sum(ens(H2[p], G2[p]) for p in H2 if p in G2), "af", len(H2))
        print("NH ens kurser:", sum(ens(np.asarray(B[m][0]), np.asarray(C[m][0])) and abs(B[m][1] - C[m][1]) < 1e-9 for m in B if m in C), "af", len(B), "| ens udsving:", sum(ens(V[m], W[m]) for m in V if m in W), "af", len(V))
        gl = {r["konto"]: r for r in ny.regn(DAG, G, C, trin, dict(ny.SALDO), (G2, C2, W))}
    else: gl = {}; print("NH mangler i cachen:", [x for x in f if not os.path.exists(x)])
    for k, r in ny_.items(): print("NH %-11s hentet nu %+.3f%% (%s handler)%s" % (k, 100 * r["afkast"], r["handler"], " | fra søgningens kurser %+.3f%% (%s handler)" % (100 * gl[k]["afkast"], gl[k]["handler"]) if k in gl else ""))
    print("NH færdig | sek.", round(time.time() - t0))
