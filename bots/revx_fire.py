"""Runde 27: glemte salgsbud i de fire største mønter (BTC, ETH, SOL, XRP) på Revolut X. De var udeladt, fordi spreadet er smalt, men der handles meget mere i dem.
Henter og regner i samme kørsel. Strengt: der sælges kun til folk, der faktisk købte dyrere, ellers til markedspris. Kun samlede tal skrives ud."""
import os
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from itertools import product

import numpy as np
from . import revolutx as rx
from .revx_vild2 import konto2

DAGE = os.environ.get("DAGE", "2026-10-14,2026-12-10,2026-12-17").split(","); PAR = os.environ.get("PAR", "BTC/EUR,ETH/EUR,SOL/EUR,XRP/EUR,SOL/USD,XRP/USD").split(","); SAG = {"som regnet": rx.NORMAL, "mellem": (.5, 10, 20, 0., 0.), "hårdt": rx.HAARDT}


def test(a):
    dag, H, B, trin = a; navne, X, M, bs, sp, ur = rx.klargoer(H, B); kt = np.array([trin[s] for s in navne]); r = np.concatenate([np.c_[H[s][H[s][:, 3] > 0][:, :3], np.full((H[s][:, 3] > 0).sum(), j)] for j, s in enumerate(navne)]); r = r[np.argsort(r[:, 0], kind="stable")]; jr = r[:, 3].astype(np.int64); ud = {}
    print("F4", dag, "halvt spread, median:", " ".join("%s %.3f%% (%d handler fra kl. %.1f)" % (s, 100 * np.median(sp[j][sp[j] > 0]) if (sp[j] > 0).any() else np.nan, len(H[s]), H[s][0, 0] / 3600) for j, s in enumerate(navne)), flush=True)
    for sag, (andre, lat, hv, maker, glid) in SAG.items():
        Y = [X[np.random.default_rng(int(dag.replace("-", "")) * 10 + k).random(len(X)) >= andre] for k in range(3 if andre else 1)]
        for x, c2, T in product((.0011, .0013, .0016, .002, .003), (0., .8), (1800, 7200)):
            for K in (145., 725.):
                w = [konto2(r[:, 0].copy(), jr.copy(), r[:, 1].copy(), r[:, 2].copy(), y[:, 0].copy(), y[:, 4].astype(np.int64), y[:, 1].copy(), y[:, 2].copy(), y[:, 3].copy(), M, bs, sp, kt, K, x, 0., hv, c2, T, .25, lat, maker, glid, 0) for y in Y]
                ud[sag, x, c2, T, K] = (100 * (np.mean([q[0][0] for q in w]) / K - 1), np.mean([q[0][1] for q in w]))
    return dag, ud


def main():
    t0 = time.time(); P = rx.revolut("/configuration/pairs"); P = P.get("data", P); trin = {p: float(P[p]["quote_step"]) for p in PAR}; A = []; m = sorted({p.split("/")[0] for p in PAR} | {"EUR"})
    for dag in DAGE:
        with ThreadPoolExecutor(2) as ex: b = ex.submit(lambda: {k: rx.binance(k, dag) for k in m}); H = {p: rx.handler(p, dag, int(os.environ.get("SIDER", "200"))) for p in PAR}; B = b.result()
        A.append((dag, H, B, trin)); print("F4 hentet", dag, "| sek.", round(time.time() - t0), flush=True)
    R = dict(map(test, A)); print("F4", len(R), "dage | sek.", round(time.time() - t0))
    for sag in SAG:
        for K in (145., 725.):
            k = sorted({k[1:4] for k in next(iter(R.values()))}, key=lambda k: -np.mean([R[d][(sag, *k, K)][0] for d in R]))
            for z in k[:4]: print("F4 %-10s %3.0f USD køb %.2f%% under, salg %.1f x halvt spread, højst %d min: %s %%/dag, %.0f køb" % (sag, K, 100 * z[0], z[1], z[2] / 60, " ".join("%+.2f" % R[d][(sag, *z, K)][0] for d in R), np.mean([R[d][(sag, *z, K)][1] for d in R])), flush=True)


if __name__ == "__main__":
    main()
