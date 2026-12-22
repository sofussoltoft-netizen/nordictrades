"""Runde 33: falske signaler. Live 22. december tabte botten på WLFI, hvor Binances mindste kurstrin er 1,6 % af kursen: Midten mellem køb og salg hopper, uden at mønten har flyttet sig.
Hvor bredt må Binances eget spread være, før vi ikke stoler på kursen? Prøves på de 24 dage, valget må se, for alle fire regler. De 24 låste dage vises for sig. Kun samlede tal."""
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from .revx_streng import SAG
from .revx_uden import periode
from .revx_udgang import klar, kol, konto3

MAPPE = "revxdata"; LOFT = (9., .01, .005, .003, .002, .0015, .001, .0005); K = float(os.environ.get("K", "145"))
REGLER = {"låst": (.003, .8, 7200, 9., False), "hurtig": (.004, 0., 7200, 9., False), "vild": (.004, 0., 7200, 9., True), "begge": (.004, .8, 14400, -.001, True)}


def en(dag):
    import pickle
    r, q, X, M, bs, sp, kt, moent = klar(dag); fr = int(dag.replace("-", "")); ud = {}; top = {s.split("/")[0] + "/" + s.split("/")[1] for s in pickle.load(open(f"{MAPPE}/{dag}.pkl", "rb"))}; H2 = pickle.load(open(f"{MAPPE}/v{dag}.pkl", "rb"))[0]
    from . import revolutx as rx
    navne = [s for s in {**H2, **pickle.load(open(f"{MAPPE}/{dag}.pkl", "rb"))}]; assert len(moent) <= len(navne); j = r[:, 3].astype(int); er_top = np.zeros(len(moent), bool)
    B, B2 = pickle.load(open(f"{MAPPE}/m{dag}.pkl", "rb")), pickle.load(open(f"{MAPPE}/v{dag}.pkl", "rb"))[2]; A = {**H2, **pickle.load(open(f"{MAPPE}/{dag}.pkl", "rb"))}; navne = [s for s, x in A.items() if s.split("/")[0] in {**B2, **B} and len(x) >= 20]; assert len(navne) == len(moent) and all(s.split("/")[0] == m for s, m in zip(navne, moent)); er_top = np.array([s in top for s in navne])
    rng = {sag: [np.random.default_rng(fr * 10 + k) for k in range(4 if SAG[sag][0] else 1)] for sag in SAG}; D = {sag: [(X[g.random(len(X)) >= SAG[sag][0]], q[g.random(len(q)) >= SAG[sag][0]]) for g in rng[sag]] for sag in SAG}
    for navn, (x, c2, T, y, vild) in REGLER.items():
        for loft in LOFT:
            m = (bs[j] <= loft) & (er_top[j] | vild); R = kol(r[m])
            for sag, (andre, lat, hv, maker, glid) in SAG.items():
                w = [konto3(*R, *kol(a), a[:, 3].copy(), *kol(b), M, sp, kt, K, x, hv, c2, T, y, .25, lat, maker, glid) for a, b in D[sag]]; ud[navn, loft, sag] = (100 * (np.mean([z[0] for z in w]) / K - 1), np.mean([z[1] for z in w]))
                if loft == 9. and sag == "mellem": res = np.mean([z[3] for z in w], 0) / K * 100; ud[navn, "pr. spread"] = [(float(bs[i]), float(res[i])) for i in range(len(res)) if res[i]]
    return dag, ud, [(m, float(b)) for m, b in {m: b for m, b in zip(moent, bs)}.items()]


def main():
    dage = sorted(x[1:-4] for x in os.listdir(MAPPE) if x.startswith("v2") and os.path.exists(f"{MAPPE}/m{x[1:-4]}.pkl")); alle = sorted(x[1:-4] for x in os.listdir(MAPPE) if x.startswith("m2")); set_ = set() if os.environ.get("SET") == "ingen" else set(alle[::2]); t0 = time.time(); en(dage[0])
    with ProcessPoolExecutor(4) as ex: L = [*ex.map(en, dage)]
    R = {d: u for d, u, _ in L}; S = {d: s for d, _, s in L}; print("GR", len(dage), "dage | sek.", round(time.time() - t0), flush=True); b = np.array([x for s in S.values() for _, x in s]); print("GR Binances typiske spread pr. mønt og dag, 10/25/50/75/90/95/99 %:", " ".join("%.3f%%" % (100 * v) for v in np.percentile(b, (10, 25, 50, 75, 90, 95, 99)))); grov = {}
    for s in S.values():
        for m, x in s:
            if x > .002: grov.setdefault(m, []).append(100 * x)
    print("GR mønter med over 0,2 %% spread på Binance:", " ".join("%s %.2f%% (%d dage)" % (m, np.median(v), len(v)) for m, v in sorted(grov.items(), key=lambda z: -np.median(z[1])))[:1500])
    for navn in REGLER:
        z = np.array([p for d in dage for p in R[d][navn, "pr. spread"]]); print("GR %-6s mellem, resultat pr. dag efter Binances spread: %s" % (navn, " | ".join("%.2f-%.2f%%: %+.3f%% (%d)" % (100 * a, 100 * c, z[(z[:, 0] > a) & (z[:, 0] <= c), 1].sum() / len(dage), ((z[:, 0] > a) & (z[:, 0] <= c)).sum()) for a, c in ((-1, .0005), (.0005, .001), (.001, .0015), (.0015, .002), (.002, .003), (.003, .005), (.005, .01), (.01, 1)))), flush=True)
    P = ("jan-jun", "jul-sep", "okt-dec", "8.-21. dec")
    for del_, D in (("set", [d for d in dage if d in set_]), ("LÅST", [d for d in dage if d not in set_])):
        for navn in REGLER if D else ():
            for sag in SAG:
                for loft in LOFT:
                    a = np.array([R[d][navn, loft, sag][0] for d in D]); print("GR %-4s %-6s %-10s spread højst %s: %+.2f%%/dag (%d af %d i plus, værste %+.1f), %.0f køb | %s" % (del_, navn, sag, "alt   " if loft == 9 else "%.2f%%" % (100 * loft), a.mean(), (a > 0).sum(), len(a), a.min(), np.mean([R[d][navn, loft, sag][1] for d in D]), " ".join("%+.2f" % np.mean([R[d][navn, loft, sag][0] for d in D if periode(d) == p]) for p in P if any(periode(d) == p for d in D))), flush=True)


if __name__ == "__main__":
    main()
