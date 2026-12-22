"""Runde 29, del 2: glemte bud i mønter, der kun har en future på Binance. De fire låste regler uden ændringer (og uden mønter med over 0,5 % spread på Binance).
Alene, og oven i de par, botten allerede må købe. Valget om at tage dem med må kun ses på de dage, der er hentet her; de låste dage hentes bagefter, hvis det ser godt ud. Kun samlede tal."""
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from . import revolutx as rx
from .revx_grov import REGLER
from .revx_streng import SAG
from .revx_uden import periode
from .revx_udgang import kol, konto3

MAPPE, GROV = "revxdata", .005
VALG = ("nu", "kun de 20", "kun vilde", "kun 20 + vilde", "nu + 20", "nu + vilde", "nu + 20 + vilde")


def en(dag):
    H, B = pickle.load(open(f"{MAPPE}/{dag}.pkl", "rb")), pickle.load(open(f"{MAPPE}/m{dag}.pkl", "rb")); H2, V, B2, par = pickle.load(open(f"{MAPPE}/v{dag}.pkl", "rb")); HF, VF, BF, par2, oms, T = pickle.load(open(f"{MAPPE}/f{dag}.pkl", "rb"))
    A = {**HF, **H2, **H}; navne, X, M, bs, sp, ur = rx.klargoer(A, {**BF, **B2, **B}); kt = np.array([{**par2, **par}.get(s, 0.) for s in navne]); fr = int(dag.replace("-", "")); moent = np.array([s.split("/")[0] for s in navne])
    top, spot, f20 = (np.array([s in x for s in navne]) for x in (H, {**H2, **H}, T)); W = np.array([{**VF, **V}.get(m, np.zeros(1440, np.float32)) for m in moent])
    def side(g): r = np.concatenate([np.c_[(x := A[s])[x[:, 3] == g][:, :3], np.full((x[:, 3] == g).sum(), j)] for j, s in enumerate(navne)]); return r[np.argsort(r[:, 0], kind="stable")]
    r, q = side(1), side(-1); j = r[:, 3].astype(np.int64); vild = W[j, np.maximum(r[:, 0].astype(int) // 60 - 1, 0)] >= .15; fin = bs[j] <= GROV; f = ~spot[j]; ud = {}
    for sag, (andre, lat, hv, maker, glid) in SAG.items():
        D = []
        for k in range(4 if andre else 1): g = np.random.default_rng(fr * 10 + k); D.append((X[g.random(len(X)) >= andre], q[g.random(len(q)) >= andre]))
        for navn, (x, c2, T_, y, vilde) in REGLER.items():
            nu = top[j] | (vilde & spot[j] & vild); a, b = f & f20[j], f & vild; maa = dict(zip(VALG, (nu, a, b, a | b, nu | a, nu | b, nu | a | b)))
            for K in (145., 725.):
                for n, m in maa.items():
                    w = [konto3(*kol(r[m & fin]), *kol(o), o[:, 3].copy(), *kol(p), M, sp, kt, K, x, hv, c2, T_, y, .25, lat, maker, glid) for o, p in D]; res = np.mean([z[3] for z in w], 0) / K; bm = {}
                    for i, v in enumerate(res): bm[moent[i]] = bm.get(moent[i], 0.) + v
                    ud[navn, sag, K, n] = (100 * (np.mean([z[0] for z in w]) / K - 1), np.mean([z[1] for z in w]), {m2: 100 * v for m2, v in bm.items() if v})
    return dag, ud, dict(par=len(HF), i_brug=int((sp[~spot] > 0).any(1).sum()) if (~spot).any() else 0, spread=100 * float(np.median(bs[~spot])) if (~spot).any() else 0., grove=sorted(set(moent[(~spot) & (bs > GROV)])))


def main():
    dage = sorted(x[1:-4] for x in os.listdir(MAPPE) if x.startswith("f2") and os.path.exists(f"{MAPPE}/v{x[1:-4]}.pkl") and x[1:-4] in os.environ.get("DAGE", x)); t0 = time.time(); en(dage[0])
    with ProcessPoolExecutor(4) as ex: L = [*ex.map(en, dage)]
    R, I = {d: u for d, u, _ in L}, {d: i for d, _, i in L}; P = ("jan-jun", "jul-sep", "okt-dec", "8.-21. dec"); print("F2", len(dage), "dage | sek.", round(time.time() - t0), "| par/i brug/typisk spread på futuren %:", " ".join("%d/%d/%.2f" % (i["par"], i["i_brug"], i["spread"]) for i in I.values()), "| for upræcise:", sorted({m for i in I.values() for m in i["grove"]}), flush=True)
    for navn in REGLER:
        for sag in SAG:
            for K in (145., 725.):
                for n in VALG:
                    a = np.array([R[x][navn, sag, K, n][0] for x in dage]); ud = []
                    for p in P:
                        d = [x for x in dage if periode(x) == p]
                        if d: ud.append("%s %+.2f (%.0f køb)" % (p, np.mean([R[x][navn, sag, K, n][0] for x in d]), np.mean([R[x][navn, sag, K, n][1] for x in d])))
                    print("F2 %-6s %-10s %3.0f USD %-15s %+.2f%%/dag median %+.2f (%d af %d i plus, værste %+.1f) |" % (navn, sag, K, n, a.mean(), np.median(a), (a > 0).sum(), len(a), a.min()), " | ".join(ud), flush=True)
        for sag in ("som regnet", "hårdt"):
            bm = {}
            for d in dage:
                for m, v in R[d][navn, sag, 145., "kun 20 + vilde"][2].items(): bm.setdefault(m, []).append(v)
            s = sorted(((sum(v) / len(dage), len(v), m) for m, v in bm.items()), reverse=True); print("F2 %-6s %-10s pr. mønt (%%/dag, dage handlet): %s" % (navn, sag, " ".join("%s %+.2f (%d)" % (m, v, k) for v, k, m in s)[:1500]), flush=True)


if __name__ == "__main__":
    main()
