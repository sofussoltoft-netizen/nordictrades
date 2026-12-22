"""Lægger de fuldt hentede handler (revx_fuld_hent.py) ind over de afkortede, før et regnestykke køres."""
import glob
import os
import pickle

MAPPE = "revxdata"
if __name__ == "__main__":
    F = {}; n = 0
    for f in glob.glob(f"{MAPPE}/fuld*.pkl"): F |= pickle.load(open(f, "rb"))
    for x in sorted({k[0] for k in F}):
        if not os.path.exists(f"{MAPPE}/{x}"): continue
        D = pickle.load(open(f"{MAPPE}/{x}", "rb")); H = D if x[0] == "2" else D[0]
        for (y, p), h in F.items():
            if y == x and p in H and len(h) > len(H[p]): H[p] = h; n += 1
        pickle.dump(D, open(f"{MAPPE}/{x}", "wb"))
    print("RET", n, "par-dage er nu hele", flush=True)
