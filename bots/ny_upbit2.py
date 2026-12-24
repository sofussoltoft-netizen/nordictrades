"""Uafhængigt tjek af Upbit-reglen på årene, hvor vi ikke har meldingerne: en ny won-mønts første timekurs på Upbit viser, hvornår handlen begyndte (samme dag eller dagen efter meldingen).
Kort salg på Binances futures 1-3 timer efter første handelstime, hold 8 timer, luk senest 23 UTC. 0,3 % i omkostning, rente ikke med. Kun samlede tal."""
import glob
import pickle
import time

import numpy as np


def main():
    D = {}
    for f in glob.glob("nydata/**/upbit*.pkl", recursive=True): D |= pickle.load(open(f, "rb"))
    X = []
    for m, (u, b) in D.items():
        if b is None or len(u) < 50 or u[0, 0] < 1641600000: continue
        t0 = u[0, 0]; T = b[:, 0] / 1000
        if T[0] > t0 - 86400: continue                                                 # futuren skal have været der i mindst et døgn
        for vent in (1, 2, 3):
            i = np.searchsorted(T, t0 + vent * 3600)
            if i >= len(T) or T[i] - t0 > 6 * 3600: continue
            for H in (4, 8, 12):
                j = np.searchsorted(T, min(T[i] + H * 3600, T[i] // 86400 * 86400 + 82800))
                if j > i + 1 and j < len(T): X.append((time.gmtime(t0).tm_year, vent, H, -(b[j, 1] / b[i, 1] - 1) - .003))
    X = np.array(X); print("mønter", len(D), "nye på Upbit med future", (np.sum((X[:, 1] == 1) & (X[:, 2] == 8))))
    for vent in (1, 2, 3):
        for H in (4, 8, 12):
            o = []
            for y in (2022, 2023, 2024, 2025, 2026):
                r = X[(X[:, 0] == y) & (X[:, 1] == vent) & (X[:, 2] == H), 3]
                o.append(f"{y}: n {len(r)} {100 * r.mean():+.1f} % (plus {(r > 0).mean():.0%})" if len(r) else f"{y}: 0")
            print("vent", vent, "hold", H, "|", " | ".join(o))


if __name__ == "__main__":
    main()
