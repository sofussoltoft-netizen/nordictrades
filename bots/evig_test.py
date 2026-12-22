"""Runde 18, del 2: den låste regel for glemte salgsbud (fra Revolut X) prøvet uændret på evighedsfutures, også den anden vej (glemte købsbud, som vi sælger kort til). Kort regnes som et køb af den omvendte kurs.
Først: hvor tit handler nogen til en kurs, der er mindst x ved siden af Binance, og hvor meget?"""
import glob
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from . import revolutx as rx
from .revx_snup4 import konto

MAPPE = "revxdata"
SAGER = {"som regnet": (0., 3, 10, .0002, 0., .0005), "2 s langsom": (0., 20, 30, .0002, 0., .0005), "andre tager 80 %": (.8, 3, 10, .0002, 0., .0005), "hårdt": (.8, 20, 30, .0005, .0005, .0005)}
X = (.0015, .002, .003, .005)


def en(fil):
    H = pickle.load(open(fil, "rb")); B = pickle.load(open(fil.replace(f"{MAPPE}/", f"{MAPPE}/m-"), "rb")); dag = fil[-14:-4]
    navne, Y, M, bs, sp, _ = rx.klargoer(H, B); P = len(navne)
    r = np.concatenate([np.c_[H[s], np.full(len(H[s]), j)] for j, s in enumerate(navne)]); r = r[np.argsort(r[:, 0], kind="stable")]
    # omvendt kurs: et købsbud bliver til et salgsbud
    M2 = np.concatenate([M, 1 / M]); bs2, sp2 = np.r_[bs, bs], np.concatenate([sp, sp]); kt = np.zeros(2 * P)
    vend = lambda x: np.c_[x[:, 0], 1 / x[:, 1], x[:, 2] * x[:, 1] ** 2, -x[:, 3], x[:, 4] + P]
    kob = np.concatenate([r, vend(r)]); kob = kob[kob[:, 3] > 0]; kob = kob[np.argsort(kob[:, 0], kind="stable")]
    alle = np.concatenate([Y, vend(Y)]); alle = alle[np.argsort(alle[:, 0], kind="stable")]
    g = (kob[:, 0] * 10).astype(int); j = kob[:, 4].astype(int); usd = kob[:, 1] * kob[:, 2]; ok = (g > 108000) & (sp2[j, g // 10] > 0)
    e = {hv: np.minimum(M2[j, np.maximum(g - 4, 0)], M2[j, np.maximum(g - 3 - hv, 0)]) / kob[:, 1] - 1 for hv in (0, 10, 30)}
    tal = [(len(np.unique(((kob[z, 0] // 5) * 1000 + j[z]).astype(np.int64))), usd[z].sum(), (usd * e[hv])[z].sum()) for hv in (0, 10, 30) for x in X for z in [ok & (e[hv] > x)]]
    ud = {}
    for sag, (andre, lat, hv, maker, glid, taker) in SAGER.items():
        Q = [alle[np.random.default_rng(k).random(len(alle)) >= andre] for k in range(3 if andre else 1)]
        for x in X:
            for vej, f in (("begge veje", lambda j: j >= 0), ("kun køb", lambda j: j < P), ("kun kort", lambda j: j >= P)):
                if vej != "begge veje" and x != .003: continue
                k = kob[f(kob[:, 4])]
                for K in (145., 725.):
                    a = [konto(k[:, 0].copy(), k[:, 4].astype(np.int64), k[:, 1].copy(), k[:, 2].copy(), q[:, 0].copy(), q[:, 4].astype(np.int64), q[:, 1].copy(), q[:, 2].copy(), q[:, 3].copy(), M2, bs2, sp2, kt, K, lat, hv, maker, glid, x, .8, 7200, taker) for q in Q]
                    ud[(sag, x, vej, K)] = (np.mean([v[0] for v in a]), np.mean([len(v[2]) for v in a]))
    h = sp[:, 10800:].ravel(); return dag, P, len(r), (r[:, 1] * r[:, 2]).sum(), 100 * np.median(h[h > 0]) if (h > 0).any() else np.nan, (h > 0).mean(), tal, ud


def main():
    for boers in ("okx", "kraken"):
        F = sorted(glob.glob(f"{MAPPE}/{boers}-*.pkl")); t0 = time.time()
        if not F: continue
        en(F[0])
        with ProcessPoolExecutor(4) as ex:
            R = list(ex.map(en, F))
        print("EV2", boers, len(F), "dage, mønter %.0f, handler pr. dag %.0f, omsat %.1f mio. USD, halvt spread median %.3f%%, dækket %.0f%% | sek." % (*np.mean([r[1:4] for r in R], 0) / [1, 1, 1e6], np.median([r[4] for r in R]), 100 * np.mean([r[5] for r in R])), round(time.time() - t0), flush=True)
        t = np.mean([r[6] for r in R], 0).reshape(3, len(X), 3)
        for i, hv in enumerate((0, 1, 3)):
            print("EV2", boers, "glemt i mindst %d s, pr. dag:" % hv, " | ".join("over %.2f%%: %.0f gange, %.0f USD, fordel %.1f USD" % (100 * x, *t[i, k]) for k, x in enumerate(X)), flush=True)
        for k in R[0][7]:
            a = np.array([r[7][k] for r in R]); print("EV2 %s %-17s over %.2f%% %-10s %.0f USD: %+.2f%%/dag, plus %d af %d, %.0f handler | %s" % (boers, k[0], 100 * k[1], k[2], k[3], 100 * a[:, 0].mean(), (a[:, 0] > 0).sum(), len(a), a[:, 1].mean(), " ".join("%+.2f" % (100 * v) for v in a[:, 0])), flush=True)


if __name__ == "__main__":
    main()
