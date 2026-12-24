"""Runde 15, del 10: hvad skete der på den ene meget gode dag (DAG)? Hvilke par gav gevinsten, og ser handlerne rigtige ud? Kun vores egne papirhandler skrives, afrundet, ingen rådata."""
import os
import pickle
from collections import defaultdict

import numpy as np
from . import revolutx as rx
from .revx_snup4 import konto

MAPPE = "revxdata"


def main():
    for dag in os.environ["DAG"].split(","):
        H, B = pickle.load(open(f"{MAPPE}/{dag}.pkl", "rb")), pickle.load(open(f"{MAPPE}/m{dag}.pkl", "rb"))
        navne, X, M, bs, sp, ur = rx.klargoer(H, B); q = pickle.load(open(f"{MAPPE}/kurstrin.pkl", "rb")); kt = np.array([q.get(s, 0.) for s in navne])
        r = np.concatenate([np.c_[H[s][H[s][:, 3] > 0][:, :3], np.full((H[s][:, 3] > 0).sum(), j)] for j, s in enumerate(navne)]); r = r[np.argsort(r[:, 0], kind="stable")]
        for navn, x, c2 in (("låst", .003, .8), ("hurtig", .004, 0.)):
            for sag, (andre, lat, hv, maker, glid) in (("som regnet", rx.NORMAL), ("hårdt", rx.HAARDT)):
                Y = X[np.random.default_rng(int(dag.replace("-", ""))).random(len(X)) >= andre]
                u, D, L = konto(r[:, 0].copy(), r[:, 3].astype(np.int64), r[:, 1].copy(), r[:, 2].copy(), Y[:, 0].copy(), Y[:, 4].astype(np.int64), Y[:, 1].copy(), Y[:, 2].copy(), Y[:, 3].copy(), M, bs, sp, kt, 145., lat, hv, maker, glid, x, c2)
                L = np.array(L).reshape(-1, 4); s = defaultdict(list)
                for j, t, sek, res in L: s[navne[int(j)]].append((res, t / 36000, sek))
                o = sorted(s, key=lambda p: -sum(v[0] for v in s[p]))
                print("SD", dag, navn, sag, "%+.2f%%, %d handler | købt billigt %+.1f, undervejs %+.1f, solgt %+.1f, gebyr %+.1f | mest:" % (100 * u, len(L), *100 * D), ", ".join("%s %+.1f%% på %d handler" % (p, 100 * sum(v[0] for v in s[p]) / 4, len(s[p])) for p in o[:5]), "| mindst:", ", ".join("%s %+.1f%% (%d)" % (p, 100 * sum(v[0] for v in s[p]) / 4, len(s[p])) for p in o[-3:]), flush=True)
                if sag == "som regnet" or navn == "hurtig":
                    p = o[0]; print("SD   ", p, "handler (kl., sekunder ejet, resultat):", " ".join("%02d.%02d/%d/%+.1f%%" % (int(h), int(h % 1 * 60), sek, 100 * res) for res, h, sek in s[p][:45]), flush=True)
        j = navne.index(o[0]); m = M[j, ::36000]; h = sp[j, ::3600]; a = H[o[0]]
        print("SD   ", o[0], "Binance-kurs pr. time, indeks:", " ".join("%.0f" % (100 * v / m[0]) for v in m), "| halvt spread %:", " ".join("%.2f" % (100 * v) for v in h), "| handler %d, omsat %.0f USD, skævhed kl. 3-23: %s" % (len(a), (a[:, 1] * a[:, 2]).sum(), " ".join("%+.1f" % (100 * (np.median(a[(a[:, 0] // 3600) == k, 1] / M[j, (a[(a[:, 0] // 3600) == k, 0] * 10).astype(int)]) - 1)) for k in range(3, 24) if ((a[:, 0] // 3600) == k).any())), flush=True)


if __name__ == "__main__":
    main()
