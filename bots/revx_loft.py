"""Kontrol: hvor mange par og dage ramte loftet på antal handler, da kurserne blev hentet (så morgenen mangler)? Uden kurser i udskriften."""
import os
import pickle

import numpy as np

MAPPE = "revxdata"
if __name__ == "__main__":
    tot = {}
    for x in sorted(os.listdir(MAPPE)):
        if not (x.startswith("2026-") or x.startswith("v2026-") or x.startswith("f2026-")) or not x.endswith(".pkl"): continue
        D = pickle.load(open(f"{MAPPE}/{x}", "rb")); H = D if x[0] == "2" else D[0]; n = {p: len(h) for p, h in H.items()}; r = {p: (k, H[p][0, 0] / 3600) for p, k in n.items() if k >= 2400 and k % 100 == 0 or (k >= 1000 and H[p][0, 0] > 7200)}
        print("LO %-16s %3d par, %6d handler, flest %5d | måske afkortet: %d: %s" % (x[:-4], len(H), sum(n.values()), max(n.values(), default=0), len(r), " ".join("%s %d fra kl. %.1f" % (p, k, t) for p, (k, t) in sorted(r.items(), key=lambda z: -z[1][1]))[:700]), flush=True)
        for p, (k, t) in r.items(): tot.setdefault(x[0] if x[0] in "vf" else "top", []).append(t)
    for k, v in tot.items(): print("LO i alt", k, len(v), "par-dage afkortet, mangler i snit %.1f timer" % np.mean(v))
