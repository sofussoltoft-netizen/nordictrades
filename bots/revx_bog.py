"""Runde 13, del 4: optager ordrebogen på Revolut X i ca. halvanden time og tjekker, at de offentlige handler sker til bogens bedste priser.
Kun hvis de gør det, kan et bedre bud fra os regne med at komme først."""
import json
import os
import pickle
import time
import urllib.request

import numpy as np
from .revx import get

PAR = os.environ.get("PAR", "FET/EUR,WLD/EUR,TRX/EUR,LTC/EUR,ONDO/EUR,NEAR/EUR").split(",")
MIN = float(os.environ.get("MIN", 80))


def main():
    os.makedirs("revxdata", exist_ok=True)
    t0, B = time.time(), {p: [] for p in PAR}
    while time.time() < t0 + MIN * 60:
        for p in PAR:
            try:
                a = time.time()
                r = get(f"/2.0/public/order-book/{p.replace('/', '-')}", limit=10, region="EEA")
                b = time.time(); d = r["data"]
                f = lambda L: [(float(x["price"]), float(x["quantity"]), int(x.get("count", 0))) for x in L]
                B[p].append((a, b, r["metadata"]["timestamp"] / 1000, sorted(f(d["bids"]), reverse=True), sorted(f(d["asks"]))))
            except Exception as e:
                print("FEJL", p, repr(e)[:200], flush=True)
    t1 = time.time()
    time.sleep(5)
    H = {}
    for p in PAR:
        q, ud = dict(region="EEA", symbol=p, start_date=int(t0 * 1000), end_date=int(t1 * 1000), limit=100), []
        while True:
            r = get("/1.0/public/trades/all", **q)
            ud += [(x["timestamp"] / 1000, float(x["price"]), float(x["quantity"]), 1 if x["side"] == "buy" else -1) for x in r.get("data", [])]
            c = (r.get("metadata") or {}).get("next_cursor")
            if not c:
                break
            q["cursor"] = c
        H[p] = np.array(sorted(ud)) if ud else np.zeros((0, 4))
    pickle.dump((B, H), open(f"revxdata/bog{int(t0)}.pkl", "wb"))
    for p in PAR:
        X, h = B[p], H[p]
        ts = np.array([x[2] for x in X]); bb = np.array([x[3][0][0] for x in X]); ba = np.array([x[4][0][0] for x in X])
        mid = (bb + ba) / 2
        print("BOG %-9s %d billeder, %d handler | spread snit %.3f%% (median %.3f%%) | bedste bud ændret %.0f%% af gangene, salg %.0f%% | beløb i bedste bud (median) %.0f, i de 10 bedste %.0f | ordrer i bedste %.1f"
              % (p, len(X), len(h), 100 * ((ba - bb) / mid).mean(), 100 * np.median((ba - bb) / mid), 100 * (np.diff(bb) != 0).mean(), 100 * (np.diff(ba) != 0).mean(), np.median([x[3][0][0] * x[3][0][1] for x in X]),
                 np.median([sum(a * b for a, b, _ in x[3]) for x in X]), np.mean([x[3][0][2] for x in X])))
        for mx in (1., 3., 10.):
            ens, bedre, daarl, n = 0, 0, 0, 0
            afst = []
            for t, pr, q, s in h:
                i = np.searchsorted(ts, t) - 1
                if i < 0 or t - ts[i] > mx:
                    continue
                n += 1
                ref = ba[i] if s > 0 else bb[i]
                e = s * (pr / ref - 1)                                  # positiv: dårligere end bogens bedste pris
                afst.append(e); ens += abs(e) < 2e-6; bedre += e <= -2e-6; daarl += e >= 2e-6
            if n:
                print("BOG    handler højst %2.0f sek. efter et billede: %3d | præcis bedste pris %3.0f%%, bedre %3.0f%%, dårligere %3.0f%% | median afstand %+.4f%%, 90%%-fraktil %+.4f%%" % (mx, n, 100 * ens / n, 100 * bedre / n, 100 * daarl / n, 100 * np.median(afst), 100 * np.quantile(np.abs(afst), .9)))


if __name__ == "__main__":
    main()
