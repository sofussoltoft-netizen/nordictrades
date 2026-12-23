"""Krakens ordrebog minut for minut efter en vilkårlig liste af hændelser (LISTE: tid mønt type). Gemmes kun i den interne cache. Regner samme låste regel: kort 1 time efter, 8 timer, spread højst 1,5 %, stop 30 %. Hændelser i 2026 hentes og vises kun med AABN=1."""
import os
import pickle
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .korea_bog_an import handel
from .kort_bog import bog, rente

LAAST = 1767225600


def main():
    t0 = time.time(); navn = os.environ["LISTE"]; fil = f"nyheddata/{navn}.pkl"; aabn = bool(os.environ.get("AABN"))
    E = [(int(a), b, c) for a, b, c in (l.split() for l in open(os.path.join(os.path.dirname(__file__), navn + ".txt")))]; R = pickle.load(open(fil, "rb")) if os.path.exists(fil) else []; har = {x[:3] for x in R}; bog_af = {x[:2]: x for x in R}
    E = [e for e in E if e not in har and 1704067200 <= e[0] < (9e9 if aabn else LAAST)]; Q = sorted({e[:2] for e in E} - set(bog_af))

    def en(q):
        t, m = q
        try: b = bog(m, t - 1800, t - t % 86400 + 86400)
        except Exception as x: return q, repr(x)[:120]
        return q, (b, rente(m, t, t - t % 86400 + 86400) if len(b) and np.isfinite(b[:, 1]).any() else [])
    fejl = defaultdict(int)
    with ThreadPoolExecutor(5) as ex:
        for q, v in ex.map(en, Q):
            if isinstance(v, str): fejl[v] += 1
            elif len(v[0]) and np.isfinite(v[0][:, 1]).any(): bog_af[q] = (*q, "", *v)
    R += [(*e, *bog_af[e[:2]][3:]) for e in E if e[:2] in bog_af]; os.makedirs("nyheddata", exist_ok=True); pickle.dump(R, open(fil, "wb"))
    print("NB", navn, len(E), "nye hændelser,", len(R), "med ordrebog, fejl", dict(list(fejl.items())[:4]), "sek", round(time.time() - t0), flush=True)
    for ty in sorted({x[2] for x in R}):
        for d, h, s, st in ((3600, 28800, 1.5, 30), (1800, 28800, 1.5, 30), (7200, 28800, 1.5, 30), (3600, 14400, 1.5, 30), (3600, 28800, 3, 30), (3600, 28800, .7, 30)):
            g, sidst = defaultdict(list), {}
            for x in sorted(R, key=lambda q: q[0]):
                if x[2] != ty or x[0] - sidst.get(x[1], 0) < 86400 or (x[0] >= LAAST and not aabn): continue
                sidst[x[1]] = x[0]; v = handel(x, d=d, h=h, s=s, stop=st)
                if v is not None and np.isfinite(v): g[x[0] // 1800 * 1800].append(v)
            if len(g) < 4: print("NB", ty, "kun", len(g)); break
            T = sorted(g); a = np.array([np.mean(g[t]) for t in T]); y = np.array([time.gmtime(t).tm_year for t in T])
            print("NB %-24s ind %3d min, %d t, spread %.1f: n %3d snit %+.2f%% med %+.2f plus %d%% t %.1f værst %+.0f |" % (ty, d // 60, h // 3600, s, len(a), a.mean(), np.median(a), 100 * (a > 0).mean(), a.mean() / a.std(ddof=1) * len(a)**.5, a.min()), " ".join("%d: %+.1f (%d)" % (q, a[y == q].mean(), (y == q).sum()) for q in np.unique(y)), flush=True)


if __name__ == "__main__":
    main()
