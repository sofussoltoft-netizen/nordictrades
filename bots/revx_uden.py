"""Runde 15, del 11: hvor meget afhænger glemte salgsbud af én mønt? Hele regnskabet køres igen uden INIT, uden de to bedste mønter i perioden, og uden hver dags bedste mønt. Begge udgaver, normalt og hårdt."""
import os
import pickle
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from . import revolutx as rx
from .revx_snup3 import konto

MAPPE = "revxdata"
NYE = ["2026-12-%02d" % x for x in (8, 9, 10, 11, 12, 14, 15, 16, 17, 18, 20, 21)]
REGLER = {"låst": (.003, .8), "hurtig": (.004, 0.)}


def periode(d):
    return "8.-21. dec" if d in NYE else "jan-jun" if d < "2026-07" else "jul-sep" if d < "2026-10" else "okt-dec"


def en(a):
    dag, uden = a
    H, B = pickle.load(open(f"{MAPPE}/{dag}.pkl", "rb")), pickle.load(open(f"{MAPPE}/m{dag}.pkl", "rb"))
    navne, X, M, bs, sp, ur = rx.klargoer(H, B); q = pickle.load(open(f"{MAPPE}/kurstrin.pkl", "rb")); kt = np.array([q.get(s, 0.) for s in navne]); fr = int(dag.replace("-", "")); moent = np.array([s.split("/")[0] for s in navne])
    r = np.concatenate([np.c_[H[s][H[s][:, 3] > 0][:, :3], np.full((H[s][:, 3] > 0).sum(), j)] for j, s in enumerate(navne)]); r = r[np.argsort(r[:, 0], kind="stable")]; jr = r[:, 3].astype(np.int64)
    ud = {}
    for navn, (x, c2) in REGLER.items():
        for sag, (andre, lat, hv, maker, glid) in (("som regnet", rx.NORMAL), ("hårdt", rx.HAARDT)):
            G = 4 if andre else 1; Y = [X[np.random.default_rng(fr * 10 + k).random(len(X)) >= andre] for k in range(G)]
            for K in (145., 725.):
                def koer(med):
                    k = med[jr]; u = [konto(r[k, 0].copy(), jr[k].copy(), r[k, 1].copy(), r[k, 2].copy(), y[:, 0].copy(), y[:, 4].astype(np.int64), y[:, 1].copy(), y[:, 2].copy(), y[:, 3].copy(), M, bs, sp, kt, K, x, 0., hv, c2, 7200, .25, lat, maker, glid) for y in Y]
                    b = defaultdict(float)
                    for j, v in enumerate(np.mean([w[1] for w in u], 0)): b[moent[j]] += v / K
                    return np.mean([w[0][0] for w in u]) / K - 1, b
                alle, b = koer(np.ones(len(navne), bool)); bedst = max(b, key=b.get)
                ud[(navn, sag, K)] = dict(alle=alle, bidrag=dict(b), bedst=bedst, uden_dagens=koer(moent != bedst)[0], **{"uden " + "+".join(u): koer(~np.isin(moent, u))[0] for u in uden})
    return dag, ud


def main():
    dage = sorted(x[1:-4] for x in os.listdir(MAPPE) if x.startswith("m2")); t0 = time.time(); en((dage[0], ()))
    with ProcessPoolExecutor(4) as ex:
        R = dict(ex.map(en, [(d, (("INIT",), ("INIT", "BICO"), ("INIT", "STRK", "BICO", "NEAR"))) for d in dage]))
    print("S9", len(dage), "dage | sek.", round(time.time() - t0), flush=True)
    for k in R[dage[0]]:
        for pn in ("jan-jun", "jul-sep", "okt-dec", "8.-21. dec"):
            D = [d for d in dage if periode(d) == pn]; A = [R[d][k] for d in D]; f = lambda n: "%+.2f (%d af %d)" % (100 * np.mean([a[n] for a in A]), sum(a[n] > 0 for a in A), len(A)); s = defaultdict(float)
            for a in A:
                for m, v in a["bidrag"].items(): s[m] += 100 * v / len(A)
            o = sorted(s, key=lambda m: -s[m])
            print("S9 %s %s %.0f %-10s alle %s | uden INIT %s | uden INIT+BICO %s | uden INIT, STRK, BICO, NEAR %s | uden hver dags bedste mønt %s | bidrag pr. dag: %s ... %s | mønter i plus %d af %d" % (*k, pn, f("alle"), f("uden INIT"), f("uden INIT+BICO"), f("uden INIT+STRK+BICO+NEAR"), f("uden_dagens"),
                  " ".join("%s %+.2f" % (m, s[m]) for m in o[:6]), " ".join("%s %+.2f" % (m, s[m]) for m in o[-3:]), sum(v > 0 for v in s.values()), len(s)), flush=True)


if __name__ == "__main__":
    main()
