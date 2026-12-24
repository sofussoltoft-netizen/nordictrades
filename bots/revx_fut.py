"""Runde 29, del 2: glemte salgsbud i mønter, der kun har en future på Binance. De låste regler uden ændringer, strengt regnet (kun solgt til folk, der faktisk købte dyrere, ellers til markedspris efter to timer).
Alene, og oven i de 56 mest handlede par og dagens vilde mønter."""
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from . import revolutx as rx
from .revx_streng import SAG
from .revx_uden import NYE, REGLER, periode
from .revx_vild2 import konto2

MAPPE = "revxdata"
VALG = ("fut 20", "fut vilde", "fut 20 + vilde", "top 56", "top 56 + fut 20", "top 56 + vilde", "alt")


def en(dag):
    H, B = pickle.load(open(f"{MAPPE}/{dag}.pkl", "rb")), pickle.load(open(f"{MAPPE}/m{dag}.pkl", "rb")); H2, V, B2, par = pickle.load(open(f"{MAPPE}/v{dag}.pkl", "rb")); HF, VF, BF, par2, oms, T = pickle.load(open(f"{MAPPE}/f{dag}.pkl", "rb"))
    A = {**HF, **H2, **H}; navne, X, M, bs, sp, ur = rx.klargoer(A, {**BF, **B2, **B}); kt = np.array([{**par, **par2}.get(s, 0.) for s in navne]); fr = int(dag.replace("-", "")); moent = np.array([s.split("/")[0] for s in navne]); top, fut, f20 = (np.array([s in x for s in navne]) for x in (H, HF, T))
    r = np.concatenate([np.c_[(x := A[s])[x[:, 3] > 0][:, :3], np.full((x[:, 3] > 0).sum(), j)] for j, s in enumerate(navne)]); r = r[np.argsort(r[:, 0], kind="stable")]; jr = r[:, 3].astype(np.int64)
    W = np.array([{**VF, **V}.get(m, np.zeros(1440, np.float32)) for m in moent]); vild = W[jr, np.maximum(r[:, 0].astype(int) // 60 - 1, 0)] >= .15; t, f, g = top[jr], fut[jr], f20[jr]
    maa = {"fut 20": g, "fut vilde": f & vild, "fut 20 + vilde": f & (vild | g), "top 56": t, "top 56 + fut 20": t | g, "top 56 + vilde": t | (vild & ~f), "alt": t | g | vild}; ud = {}
    for navn, (x, c2) in REGLER.items():
        for sag, (andre, lat, hv, maker, glid) in SAG.items():
            Y = [X[np.random.default_rng(fr * 10 + k).random(len(X)) >= andre] for k in range(4 if andre else 1)]
            for K in (145., 725.):
                for n, m in maa.items():
                    w = [konto2(r[m, 0].copy(), jr[m].copy(), r[m, 1].copy(), r[m, 2].copy(), y[:, 0].copy(), y[:, 4].astype(np.int64), y[:, 1].copy(), y[:, 2].copy(), y[:, 3].copy(), M, bs, sp, kt, K, x, 0., hv, c2, 7200, .25, lat, maker, glid, 0) for y in Y]
                    b = np.mean([q[1] for q in w], 0) / K; bm = {}
                    for j, v in enumerate(b): bm[moent[j]] = bm.get(moent[j], 0.) + v
                    ud[navn, sag, K, n] = (100 * (np.mean([q[0][0] for q in w]) / K - 1), np.mean([q[0][1] for q in w]), 100 * max(bm.values()), max(bm, key=bm.get))
    skaev = {s: float(np.median(np.abs(HF[s][:, 1] / rx.fair({**BF, **B}, s)[HF[s][:, 0].astype(int)] - 1))) for s in HF if s.split("/")[0] in BF}
    return dag, ud, dict(par=len(HF), i_brug=int((sp[fut] > 0).any(1).sum()) if fut.any() else 0, skaev=100 * float(np.median([*skaev.values()])) if skaev else 0.)


def main():
    dage = sorted(x[1:-4] for x in os.listdir(MAPPE) if x.startswith("f2") and os.path.exists(f"{MAPPE}/v{x[1:-4]}.pkl")); t0 = time.time(); en(dage[0])
    with ProcessPoolExecutor(4) as ex: L = [*ex.map(en, dage)]
    R, I = {d: u for d, u, _ in L}, {d: i for d, _, i in L}; P = ("jan-jun", "jul-sep", "okt-dec", "8.-21. dec"); print("FU", len(dage), "dage | sek.", round(time.time() - t0), "| par/i brug/typisk forskel til future i %:", " ".join("%d/%d/%.2f" % (i["par"], i["i_brug"], i["skaev"]) for i in I.values()), flush=True)
    for navn in REGLER:
        for sag in SAG:
            for K in (145., 725.):
                for n in VALG:
                    k = (navn, sag, K, n); ud = []
                    for p in P:
                        d = [x for x in dage if periode(x) == p]
                        if d: a = np.array([R[x][k][0] for x in d]); ud.append("%s %+.2f (%d af %d), %.0f køb, uden dagens bedste %+.2f" % (p, a.mean(), (a > 0).sum(), len(a), np.mean([R[x][k][1] for x in d]), np.mean([R[x][k][0] - R[x][k][2] for x in d])))
                    a = np.array([R[x][k][0] for x in dage]); print("FU %-6s %-10s %3.0f USD %-15s i alt %+.2f median %+.2f (%d af %d) |" % (navn, sag, K, n, a.mean(), np.median(a), (a > 0).sum(), len(a)), " | ".join(ud), flush=True)


if __name__ == "__main__":
    main()
