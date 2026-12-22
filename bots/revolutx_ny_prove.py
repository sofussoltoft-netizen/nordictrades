"""Kontrol: giver papirforsøgets nye kode med de vilde mønter det samme som søgekoden på fire kendte dage?"""
import os
import pickle
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from . import revolutx_ny as ny
from .revx_vild3 import en

MAPPE = "revxdata"


def dag_(d):
    H, B = pickle.load(open(f"{MAPPE}/{d}.pkl", "rb")), pickle.load(open(f"{MAPPE}/m{d}.pkl", "rb")); H2, V, B2, par = pickle.load(open(f"{MAPPE}/v{d}.pkl", "rb")); R = {r["konto"]: r for r in ny.regn(d, H, B, par, dict(ny.SALDO), (H2, B2, V))}; _, u = en(d); ud = []
    for navn, (regel, n) in dict(glemte=("låst", "top 56"), hurtig=("hurtig", "top 56"), vild=("hurtig", "top 56 + vilde")).items():
        for i, sag, K in ((1, "som regnet", 145.), (2, "hårdt", 145.), (3, "som regnet", 725.), (4, "hårdt", 725.)): ud.append("%s-%d %+.3f / %+.3f" % (navn, i, 100 * R[f"{navn}-{i}"]["afkast"], u[regel, sag, K, n, ""][0]))
    return d, ud


if __name__ == "__main__":
    dage = sorted(x[1:-4] for x in os.listdir(MAPPE) if x.startswith("v2") and os.path.exists(f"{MAPPE}/m{x[1:-4]}.pkl")); dage = dage[1::max(len(dage) // 4, 1)][:4]
    with ProcessPoolExecutor(4) as ex:
        for d, ud in ex.map(dag_, dage): print("NY", d, "ny kode / søgekode i %:", " | ".join(ud), flush=True)
