"""Runde 50-51, del 3: Krakens ordrebog minut for minut efter de koreanske børsers meldinger (noteringer, advarsler, fjernelser). Gemmes kun i den interne cache."""
import os
import pickle
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .kort_bog import bog, rente

FIL = "nyheddata/korea_bog.pkl"


def main():
    t0 = time.time(); E = [(int(a), b, c) for a, b, c in (l.split() for l in open(os.path.join(os.path.dirname(__file__), "korea_liste.txt")))]
    R = pickle.load(open(FIL, "rb")) if os.path.exists(FIL) else []; har = {x[:3] for x in R}; E = [e for e in E if e not in har and e[0] >= 1704067200]

    def en(e):
        t, m, ty = e
        try: b = bog(m, t - 1800, t - t % 86400 + 86400)
        except Exception as x: return e, repr(x)[:120]
        return e, (b, rente(m, t, t - t % 86400 + 86400) if len(b) and np.isfinite(b[:, 1]).any() else [])
    fejl = {}
    with ThreadPoolExecutor(5) as ex:
        for e, v in ex.map(en, E):
            if isinstance(v, str): fejl[v] = fejl.get(v, 0) + 1
            elif len(v[0]) and np.isfinite(v[0][:, 1]).any(): R.append((*e, *v))
    os.makedirs("nyheddata", exist_ok=True); pickle.dump(R, open(FIL, "wb")); n = {}
    for x in R:
        k = (x[2], time.gmtime(x[0]).tm_year); n[k] = n.get(k, 0) + 1
    print("KB", len(E), "hændelser spurgt,", len(R), "med ordrebog på Kraken, fejl", dict(list(fejl.items())[:5]), "sek", round(time.time() - t0), flush=True)
    for k in sorted(n): print("KB", *k, n[k])


if __name__ == "__main__":
    main()
