"""Runde 20, del 2: glemte salgsbud på vilde mønter. Må botten også købe i par uden for de 56 mest handlede, når mønten har svinget mindst W det seneste døgn (kendt minuttet før)? Og er det bedre KUN at handle vilde mønter?
Begge kendte udgaver af reglen (låst og hurtig) uden ændringer. Valgt efter den hårde regning på januar-juni; resten af året og 8.-21. december er kontrol."""
import os
import pickle
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from . import revolutx as rx
from .revx_snup3 import konto
from .revx_uden import NYE, REGLER, periode

MAPPE = "revxdata"
VALG = ["top 56", *[f"{a} {100 * w:.0f} %" for a in ("top 56 + vilde over", "kun vilde over") for w in (.15, .2, .3, .5)]]


def en(dag):
    H, B = pickle.load(open(f"{MAPPE}/{dag}.pkl", "rb")), pickle.load(open(f"{MAPPE}/m{dag}.pkl", "rb")); H2, V, B2, par = pickle.load(open(f"{MAPPE}/v{dag}.pkl", "rb")); top = set(H)
    navne, X, M, bs, sp, ur = rx.klargoer({**H2, **H}, {**B2, **B}); kt = np.array([par.get(s, 0.) for s in navne]); fr = int(dag.replace("-", "")); moent = np.array([s.split("/")[0] for s in navne]); er_top = np.array([s in top for s in navne])
    r = np.concatenate([np.c_[H.get(s, H2.get(s))[H.get(s, H2.get(s))[:, 3] > 0][:, :3], np.full((H.get(s, H2.get(s))[:, 3] > 0).sum(), j)] for j, s in enumerate(navne)]); r = r[np.argsort(r[:, 0], kind="stable")]; jr = r[:, 3].astype(np.int64)
    W = np.array([V.get(m, np.zeros(1440, np.float32)) for m in moent]); vild = W[jr, np.maximum(r[:, 0].astype(int) // 60 - 1, 0)]
    maa = {"top 56": er_top[jr], **{n: (vild >= float(n.split()[-2]) / 100) | (er_top[jr] if n[:3] == "top" else False) for n in VALG[1:]}}
    ud = {}
    for navn, (x, c2) in REGLER.items():
        for sag, (andre, lat, hv, maker, glid) in (("som regnet", rx.NORMAL), ("hårdt", rx.HAARDT)):
            G = 4 if andre else 1; Y = [X[np.random.default_rng(fr * 10 + k).random(len(X)) >= andre] for k in range(G)]
            for K in (145., 725.):
                def koer(k):
                    u = [konto(r[k, 0].copy(), jr[k].copy(), r[k, 1].copy(), r[k, 2].copy(), y[:, 0].copy(), y[:, 4].astype(np.int64), y[:, 1].copy(), y[:, 2].copy(), y[:, 3].copy(), M, bs, sp, kt, K, x, 0., hv, c2, 7200, .25, lat, maker, glid) for y in Y]
                    b = defaultdict(float)
                    for j, v in enumerate(np.mean([w[1] for w in u], 0)): b[moent[j]] += v / K
                    return np.mean([w[0][0] for w in u]) / K - 1, np.mean([w[0][1] for w in u]), b
                for n in VALG:
                    a, h, b = koer(maa[n]); bedst = max(b, key=b.get)
                    ud[(navn, sag, K, n)] = (a, h, dict(b), koer(maa[n] & (moent[jr] != bedst))[0], koer(maa[n] & (moent[jr] != "INIT"))[0])
    return dag, len(navne), int(er_top.sum()), ud


def main():
    dage = sorted(x[1:-4] for x in os.listdir(MAPPE) if x.startswith("v2")); t0 = time.time(); en(dage[0])
    with ProcessPoolExecutor(3) as ex:
        R = {r[0]: r[1:] for r in ex.map(en, dage)}
    P = ("jan-jun", "jul-sep", "okt-dec", "8.-21. dec"); print("S10", len(dage), "dage, par i snit %.0f, heraf top %.0f | sek." % tuple(np.mean([r[:2] for r in R.values()], 0)), round(time.time() - t0), flush=True)
    for navn in REGLER:
        for sag in ("hårdt", "som regnet"):
            for n in VALG:
                f = lambda p, K, i: 100 * np.array([R[d][2][(navn, sag, K, n)][i] for d in dage if periode(d) == p])
                print("S10 %-6s %-10s %-28s" % (navn, sag, n), " | ".join("%s %+.2f/%+.2f (%d af %d), %.0f handler, uden INIT %+.2f, uden dagens bedste %+.2f" % (p, f(p, 145., 0).mean(), f(p, 725., 0).mean(), (f(p, 145., 0) > 0).sum(), len(f(p, 145., 0)), f(p, 145., 1).mean() / 100, f(p, 145., 4).mean(), f(p, 145., 3).mean()) for p in P), flush=True)
    v = {(navn, n): np.mean([[R[d][2][(navn, "hårdt", K, n)][0] for K in (145., 725.)] for d in dage if periode(d) == "jan-jun"]) for navn in REGLER for n in VALG}; b = max(v, key=v.get)
    print("S10 bedst på jan-jun, hårdt:", b, "%+.2f" % (100 * v[b]), "| dag for dag, 1.000 kr, hårdt:", " ".join("%s %+.1f" % (d[5:], 100 * R[d][2][(b[0], "hårdt", 145., b[1])][0]) for d in dage), flush=True)
    for p in P:
        s = defaultdict(float); D = [d for d in dage if periode(d) == p]
        for d in D:
            for m, x in R[d][2][(b[0], "hårdt", 145., b[1])][2].items(): s[m] += 100 * x / len(D)
        o = sorted(s, key=lambda m: -s[m]); print("S10 bedst, bidrag pr. dag", p, " ".join("%s %+.2f" % (m, s[m]) for m in o[:8]), "...", " ".join("%s %+.2f" % (m, s[m]) for m in o[-4:]), flush=True)


if __name__ == "__main__":
    main()
